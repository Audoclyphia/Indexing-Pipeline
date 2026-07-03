"""
RabbitMQ Messaging Service

Unified service for handling RabbitMQ communication with protobuf serialization.

Queue Architecture:
    audoc_indexing    ->  Indexing Pipeline (this service listens here)
    audoc_generation  <-  Forwards to Multi-Agents service after indexing
"""

import pika
import logging
import threading
import time
from typing import Callable, Optional, Dict, Any, List
from dataclasses import dataclass
from datetime import datetime

from google.protobuf.message import DecodeError

from ..protobuf.generated import documentation_service_pb2 as pb
from ..protobuf.mapper import ProtobufMapper
from ....core.config import get_settings
from ....schemas.entities.task import DocumentationTask
from ....schemas.enums.task_type import TaskStatus

from src.schemas.entities.indexing_result import IndexingResult


logger = logging.getLogger(__name__)


@dataclass
class MessageContext:
    """Context for a received message."""
    delivery_tag: int
    correlation_id: Optional[str]
    reply_to: Optional[str]
    retry_count: int
    timestamp: datetime


class RabbitMQService:
    """
    Unified RabbitMQ service for the AI documentation generation system.
    """
    
    def __init__(self):
        self.settings = get_settings().rabbitmq
        self.connection: Optional[pika.BlockingConnection] = None
        # Separate channels for consume and publish to avoid cross-role blocking
        self.consume_channel: Optional[pika.adapters.blocking_connection.BlockingChannel] = None
        self.publish_channel: Optional[pika.adapters.blocking_connection.BlockingChannel] = None
        self.mapper = ProtobufMapper()
        self._is_consuming = False
        self._lock = threading.Lock()
        self._in_flight_lock = threading.Lock()
        # Maps delivery_tag → context dict for tasks whose worker thread has
        # finished but the result hasn't been published/acked yet.
        self._in_flight: Dict[int, Dict[str, Any]] = {}
    
    # ==================== Connection Management ====================
    
    def connect(self) -> None:
        """Establish connection to RabbitMQ with queue setup."""
        with self._lock:
            if self.connection and getattr(self.connection, "is_open", False):
                return

            try:
                params = pika.URLParameters(self.settings.url)
                params.heartbeat = 600
                params.blocked_connection_timeout = 300

                self.connection = pika.BlockingConnection(params)
                # Create separate consume and publish channels
                self.consume_channel = self.connection.channel()
                self.publish_channel = self.connection.channel()

                # Declare queues (durable for persistence) on the consume channel
                self._declare_queues()

                # Set QoS for fair dispatch on consume channel
                self.consume_channel.basic_qos(prefetch_count=self.settings.prefetch_count)

                logger.info("✅ Connected to RabbitMQ")
                logger.info(f"   📥 Listening on: {self.settings.input_queue}")
                logger.info(f"   📤 Publishing to: {self.settings.output_queue}")

            except pika.exceptions.AMQPConnectionError as e:
                logger.error(f"❌ Failed to connect to RabbitMQ: {e}")
                raise

    def _declare_queues(self) -> None:
        """
        Declare queues if they don't exist.
        """
        try:
            # Ensure the input queue exists (where we listen for tasks)
            self.consume_channel.queue_declare(
                queue=self.settings.input_queue,
                durable=True,
                passive=False,
            )
            logger.info(f"   ✅ Queue ready: {self.settings.input_queue}")
        except Exception as e:
            logger.warning(f"   ⚠️ Input queue issue (may already exist): {e}")

        try:
            # Ensure output queue exists (where we publish to Multi-Agents)
            self.consume_channel.queue_declare(
                queue=self.settings.output_queue,
                durable=True,
                passive=False,
            )
            logger.info(f"   ✅ Queue ready: {self.settings.output_queue}")
        except Exception as e:
            logger.warning(f"   ⚠️ Output queue issue (may already exist): {e}")

        try:
            # Ensure backend queue exists (audoc_backend — state updates to Platform Backend)
            backend_queue = getattr(self.settings, "backend_queue", "audoc_backend")
            self.consume_channel.queue_declare(
                queue=backend_queue,
                durable=True,
                passive=False,
            )
            logger.info(f"   ✅ Queue ready: {backend_queue}")
        except Exception as e:
            logger.warning(f"   ⚠️ Backend queue issue (may already exist): {e}")

    def disconnect(self) -> None:
        """Gracefully close the connection."""
        with self._lock:
            if self.consume_channel and getattr(self.consume_channel, "is_open", False):
                try:
                    self.consume_channel.close()
                except Exception as e:
                    logger.warning(f"Error closing consume channel: {e}")

            if self.publish_channel and getattr(self.publish_channel, "is_open", False):
                try:
                    self.publish_channel.close()
                except Exception as e:
                    logger.warning(f"Error closing publish channel: {e}")

            if self.connection and getattr(self.connection, "is_open", False):
                try:
                    self.connection.close()
                except Exception as e:
                    logger.warning(f"Error closing connection: {e}")

            self.consume_channel = None
            self.publish_channel = None
            self.connection = None
            logger.info("🔌 Disconnected from RabbitMQ")

    def _ensure_connected(self) -> None:
        """Ensure we have a valid connection, reconnect if needed."""
        if not self.connection or getattr(self.connection, "is_closed", False):
            self.connect()
        if not self.consume_channel or getattr(self.consume_channel, "is_closed", False):
            self.consume_channel = self.connection.channel()
            self._declare_queues()
            self.consume_channel.basic_qos(prefetch_count=self.settings.prefetch_count)
        # Ensure we also have a dedicated publish channel
        if not self.publish_channel or getattr(self.publish_channel, "is_closed", False):
            self.publish_channel = self.connection.channel()

    # ==================== Message Parsing ====================

    def _parse_task_wrapper(self, body: bytes) -> pb.TaskWrapper:
        """Parse raw bytes into TaskWrapper protobuf."""
        wrapper = pb.TaskWrapper()
        wrapper.ParseFromString(body)
        return wrapper
    
    def _task_from_protobuf(self, wrapper: pb.TaskWrapper) -> DocumentationTask:
        """Convert TaskWrapper to domain DocumentationTask."""
        return self.mapper.task_from_wrapper(wrapper)

    @staticmethod
    def _extract_task_id(wrapper: pb.TaskWrapper) -> str:
        """Extract task_id from whichever oneof task is set on the wrapper."""
        task_field = wrapper.WhichOneof('task')
        if task_field == 'initialize_task':
            return wrapper.initialize_task.metadata.task_id
        if task_field == 'update_task':
            return wrapper.update_task.metadata.task_id
        if task_field == 'project_init_task':
            return wrapper.project_init_task.metadata.task_id
        if task_field == 'multi_agent_task':
            return wrapper.multi_agent_task.task_id
        if task_field == 'delete_task':
            return wrapper.delete_task.metadata.task_id or "unknown"
        return "unknown"

    # ==================== Publishing ====================

    def _publish_with_retry(self, exchange: str, routing_key: str, body: bytes, properties: pika.BasicProperties, max_retries: int = 5, delay: float = 2.0) -> bool:
        """Helper method to publish messages with retry logic."""
        last_error: Optional[BaseException] = None
        for attempt in range(1, max_retries + 1):
            try:
                self._ensure_connected()
                publish_chan = getattr(self, "publish_channel", None) or getattr(self, "channel", None)
                if publish_chan is None:
                    raise RuntimeError("No publish channel available for RabbitMQ")

                publish_chan.basic_publish(
                    exchange=exchange,
                    routing_key=routing_key,
                    body=body,
                    properties=properties,
                )
                return True
            except Exception as e:
                last_error = e
                logger.warning(f"⚠️ Publish failed to {routing_key} (attempt {attempt}/{max_retries}): {e}")
                
                # Close the publish channel to force recreation
                if getattr(self, "publish_channel", None) and getattr(self.publish_channel, "is_open", False):
                    try:
                        self.publish_channel.close()
                    except Exception:
                        pass
                self.publish_channel = None
                
                if attempt < max_retries:
                    time.sleep(delay)
        logger.error(f"❌ Exhausted retries for publishing to {routing_key}. Last error: {last_error}")
        if last_error is not None:
            raise last_error
        else:
            raise RuntimeError("Failed to publish message after retries")

    def publish_result(self, result: pb.TaskResult, correlation_id: str = None) -> bool:
        """
        Publish a TaskResult to the results queue.
        """
        try:
            success = self._publish_with_retry(
                exchange='',
                routing_key=self.settings.output_queue,
                body=result.SerializeToString(),
                properties=pika.BasicProperties(
                    delivery_mode=2,  # Persistent
                    content_type='application/x-protobuf',
                    correlation_id=correlation_id,
                    timestamp=int(time.time()),
                ),
            )
            if success:
                logger.info(f"📤 Published result for task {result.task_id} (status: {pb.TaskResult.TaskStatus.Name(result.status)})")
            return success

        except Exception as e:
            logger.error(f"❌ Failed to publish result: {e}")
            return False

    def publish_multi_agent_task(
        self,
        task: DocumentationTask,
        status: TaskStatus,
        commit_sha: List[str] = None,
        commit_messages: List[str] = None,
        indexing_result: IndexingResult = None,
        pull_request_url: str = None,
        errors: List[Dict[str, Any]] = None,
        project_id: str = "",
        retry_count: int = 0,
        first_attempt_at: Optional[datetime] = None,
        dead_letter_reason: Optional[str] = None,
    ) -> bool:
        """
        Build and publish a TaskWrapper whose task is multi_agent_task.
        """
        multi_agent_task = self.mapper.create_multi_agent_task(
            task=task,
            status=status,
            commit_sha=commit_sha,
            commit_message=commit_messages,
            indexing_result=indexing_result,
            pull_request_url=pull_request_url,
            errors=errors,
        )

        wrapper = pb.TaskWrapper()
        wrapper.project_id = project_id or task.project_id
        wrapper.multi_agent_task.CopyFrom(multi_agent_task)
        wrapper.retry_count = retry_count

        if first_attempt_at:
            wrapper.first_attempt_at.CopyFrom(self.mapper.datetime_to_timestamp(first_attempt_at))
        if dead_letter_reason:
            wrapper.dead_letter_reason = dead_letter_reason

        return self.publish_to_generation(wrapper)

    def publish_to_generation(self, wrapper: pb.TaskWrapper) -> bool:
        """
        Forward the enriched TaskWrapper to the generation queue.
        """
        try:
            success = self._publish_with_retry(
                exchange='',
                routing_key=self.settings.output_queue,  # Publish to Multi-Agents service
                body=wrapper.SerializeToString(),
                properties=pika.BasicProperties(
                    delivery_mode=2,  # Persistent
                    content_type='application/x-protobuf',
                    headers={
                        'proto-schema': 'documentation.TaskWrapper',
                        'x-retry-count': wrapper.retry_count,
                    },
                ),
            )
            if success:
                task_id = self._extract_task_id(wrapper)
                logger.info(f"📤 Forwarded task {task_id} to generation queue")
            return success

        except Exception as e:
            logger.error(f"❌ Failed to forward task to generation: {e}")
            return False
        
    def publish_state_update(self, repo_id: str, state: pb.RepositoryStateUpdate.State) -> bool:
        """
        Publish a repository state update to the backend queue (audoc_backend).
        """
        try:
            update = pb.RepositoryStateUpdate()
            update.repo_id = repo_id
            update.state = state

            backend_queue = getattr(self.settings, "backend_queue", "audoc_backend")

            success = self._publish_with_retry(
                exchange='',
                routing_key=backend_queue,
                body=update.SerializeToString(),
                properties=pika.BasicProperties(
                    delivery_mode=2,  # Persistent
                    content_type='application/x-protobuf',
                    headers={
                        'x-message-type': 'documentation.RepositoryStateUpdate',
                    },
                ),
            )
            if success:
                logger.info(f"📤 Published repository state update for repo {repo_id}: {pb.RepositoryStateUpdate.State.Name(state)}")
            return success

        except Exception as e:
            logger.error(f"❌ Failed to publish repository state update: {e}")
            return False

    def _log_failed_message(
        self,
        body: bytes,
        reason: str,
        original_properties: pika.BasicProperties = None,
    ) -> None:
        """Log a failed message for debugging (dead letter queue handled by RabbitMQ if configured)."""
        try:
            wrapper = pb.TaskWrapper()
            try:
                wrapper.ParseFromString(body)
                task_id = self._extract_task_id(wrapper)
            except DecodeError:
                task_id = "unparseable"

            logger.error(f"💀 Message failed - Task: {task_id}, Reason: {reason}")

        except Exception as e:
            logger.error(f"❌ Failed to log failed message: {e}")

    # ==================== Consuming ====================

    def start_consuming(
        self,
        handler: Callable[[DocumentationTask], Optional[Dict[str, Any]]],
    ) -> None:
        """
        Start consuming messages from the generation queue.
        """
        self._is_consuming = True
        retry_count = 0
        max_retry_delay = 60  # Max delay between reconnection attempts

        while self._is_consuming:
            try:
                self.connect()
                logger.info(f"📥 Waiting for tasks on {self.settings.input_queue}...")

                # Reset retry count on successful connection
                retry_count = 0

                # Define the callback
                def on_message(ch, method, properties, body):
                    self._handle_message(ch, method, properties, body, handler)

                self.consume_channel.basic_consume(
                    queue=self.settings.input_queue,
                    on_message_callback=on_message,
                    auto_ack=False,
                )

                self.consume_channel.start_consuming()

            except KeyboardInterrupt:
                logger.info("🛑 Received interrupt, stopping consumer...")
                self._is_consuming = False
                break

            except pika.exceptions.AMQPConnectionError as e:
                retry_count += 1
                delay = min(self.settings.retry_delay_seconds * retry_count, max_retry_delay)
                logger.error(f"❌ Connection lost: {e}")
                logger.info(f"🔄 Reconnecting in {delay}s (attempt {retry_count})...")
                time.sleep(delay)

            except Exception as e:
                logger.error(f"❌ Unexpected error in consumer: {e}")
                time.sleep(self.settings.retry_delay_seconds)

        self.disconnect()

    def _handle_message(
        self,
        channel: pika.adapters.blocking_connection.BlockingChannel,
        method: pika.spec.Basic.Deliver,
        properties: pika.BasicProperties,
        body: bytes,
        handler: Callable,
    ) -> None:
        """Handle a single message from the queue."""
        task = None
        wrapper = None

        try:
            # Parse the protobuf message
            wrapper = self._parse_task_wrapper(body)
            task = self._task_from_protobuf(wrapper)

            # publish state indexing to the backend
            task_type_value = getattr(task.metadata.task_type, "value", task.metadata.task_type)
            repo_id_for_update = task.repository.full_name
            if task_type_value not in ("reparse", "delete"):
                self.publish_state_update(
                    repo_id=repo_id_for_update,
                    state=pb.RepositoryStateUpdate.State.INDEXING,
                )

            repo_name = task.repository.full_name if getattr(task, 'repository', None) else "unknown"
            logger.info(f"⚡ Received task: {task.task_id} (type: {task.metadata.task_type.value})")
            logger.info(f"   Repository: {repo_name}")

            if task_type_value in ("reparse", "delete"):
                logger.info(f"Skipping publish for {task_type_value} task {task.task_id}.")
                logger.info(f"✅ Task {task.task_id} completed")
                channel.basic_ack(delivery_tag=method.delivery_tag)
                return

            # Track in-flight so the result survives a connection drop
            delivery_tag = method.delivery_tag
            with self._in_flight_lock:
                self._in_flight[delivery_tag] = {
                    "task": task,
                    "wrapper": wrapper,
                    "repo_id": repo_id_for_update,
                    "task_type": task_type_value,
                    "body": body,
                    "properties": properties,
                    "result": None,
                    "handler_error": None,
                }

            # Execute the handler (indexing/enrichment logic) in a separate thread
            # Returning immediately allows the main thread (Pika event loop) to process heartbeats
            def _run_handler():
                result = None
                handler_error = None
                try:
                    result = handler(task)
                except Exception as e:
                    handler_error = e

                # Always store the result in _in_flight first, so it survives
                # a connection drop that happens before add_callback_threadsafe.
                with self._in_flight_lock:
                    if delivery_tag in self._in_flight:
                        self._in_flight[delivery_tag]["result"] = result
                        self._in_flight[delivery_tag]["handler_error"] = handler_error

                # Try to schedule the completion callback on the main thread
                def _on_complete():
                    self._finish_message(delivery_tag)

                try:
                    if self.connection and getattr(self.connection, "is_open", False):
                        self.connection.add_callback_threadsafe(_on_complete)
                    else:
                        logger.warning(f"⚠️ Connection closed before task {task.task_id} callback. Result saved in _in_flight for post-reconnect flush.")
                except Exception:
                    logger.warning(f"⚠️ Failed to schedule callback for task {task.task_id}. Result saved in _in_flight for post-reconnect flush.")

            worker_thread = threading.Thread(target=_run_handler)
            worker_thread.start()
            # Return immediately to let Pika handle heartbeats natively

        except Exception as e:
            logger.error(f"❌ Failed to handle message: {e}")
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=True)

    def _finish_message(self, delivery_tag: int, channel=None) -> None:
        """Publish the result for an in-flight task and ack the message.

        Args:
            delivery_tag: The delivery tag of the message being finished.
            channel: Optional channel to use for ack. If None, uses the
                     current consume_channel.
        """
        with self._in_flight_lock:
            ctx = self._in_flight.pop(delivery_tag, None)

        if ctx is None:
            return

        task = ctx["task"]
        wrapper = ctx["wrapper"]
        result = ctx["result"]
        handler_error = ctx["handler_error"]
        repo_id_for_update = ctx["repo_id"]
        task_type_value = ctx["task_type"]

        ack_channel = channel or self.consume_channel

        try:
            if handler_error:
                raise handler_error

            indexing_result: IndexingResult = result.get('result') if result else None
            retry_count = wrapper.retry_count if wrapper else 0
            first_attempt_at = (
                self.mapper.timestamp_to_datetime(wrapper.first_attempt_at)
                if wrapper and wrapper.HasField('first_attempt_at')
                else None
            )

            if result and result.get('status') == TaskStatus.COMPLETED:
                self.publish_multi_agent_task(
                    task=task,
                    status=TaskStatus.COMPLETED,
                    commit_messages=task.commit_message,
                    indexing_result=indexing_result,
                    project_id=wrapper.project_id if wrapper else task.project_id,
                    retry_count=retry_count,
                    first_attempt_at=first_attempt_at,
                    dead_letter_reason=wrapper.dead_letter_reason if wrapper and wrapper.dead_letter_reason else None,
                )

                self.publish_state_update(
                    repo_id=repo_id_for_update,
                    state=pb.RepositoryStateUpdate.State.GENERATING,
                )

                logger.info(f"✅ Task {task.task_id} completed")
            else:
                error_message = "Task handler returned no result"
                if result:
                    error_message = str(result.get('error') or result.get('message') or error_message)
                raise Exception(error_message)

            if ack_channel and getattr(ack_channel, "is_open", False):
                ack_channel.basic_ack(delivery_tag=delivery_tag)

        except Exception as e:
            logger.error(f"❌ Error processing task {task.task_id}: {e}", exc_info=True)

            first_attempt_at = (
                self.mapper.timestamp_to_datetime(wrapper.first_attempt_at)
                if wrapper and wrapper.HasField('first_attempt_at')
                else None
            )
            self.publish_multi_agent_task(
                task=task,
                status=TaskStatus.FAILED,
                project_id=wrapper.project_id if wrapper else task.project_id,
                retry_count=wrapper.retry_count if wrapper else 0,
                first_attempt_at=first_attempt_at,
                dead_letter_reason=wrapper.dead_letter_reason if wrapper and wrapper.dead_letter_reason else None,
                errors=[{
                    'code': 'PROCESSING_ERROR',
                    'message': str(e),
                }],
            )

            try:
                if ack_channel and getattr(ack_channel, "is_open", False):
                    ack_channel.basic_ack(delivery_tag=delivery_tag)
            except Exception as ack_err:
                logger.error(f"Failed to ack task {task.task_id} after error: {ack_err}")

    def _flush_in_flight(self) -> None:
        """Publish and ack any in-flight task results after a reconnect.

        Called before reconnecting so that results computed by worker threads
        (while the connection was down) are not lost.
        """
        with self._in_flight_lock:
            if not self._in_flight:
                return
            pending = dict(self._in_flight)
            self._in_flight.clear()

        logger.info(f"🔄 Flushing {len(pending)} in-flight task(s) after reconnect...")

        # Ensure we have a fresh connection
        try:
            self._ensure_connected()
        except Exception as e:
            logger.error(f"❌ Cannot flush in-flight tasks — reconnection failed: {e}")
            # Put them back so they aren't lost forever
            with self._in_flight_lock:
                self._in_flight.update(pending)
            return

        for delivery_tag, ctx in pending.items():
            task = ctx.get("task")
            task_id = task.task_id if task else "unknown"
            try:
                self._finish_message(delivery_tag, channel=self.consume_channel)
                logger.info(f"✅ Flushed in-flight task {task_id}")
            except Exception as e:
                logger.error(f"❌ Failed to flush in-flight task {task_id}: {e}", exc_info=True)
                # Requeue the message so it will be retried
                try:
                    if self.consume_channel and getattr(self.consume_channel, "is_open", False):
                        self.consume_channel.basic_nack(delivery_tag=delivery_tag, requeue=True)
                except Exception:
                    pass

    def stop_consuming(self) -> None:
        """Stop the consumer gracefully, waiting for in-flight tasks to finish."""
        self._is_consuming = False
        if self.consume_channel and getattr(self.consume_channel, "is_open", False):
            try:
                self.consume_channel.stop_consuming()
            except Exception as e:
                logger.warning(f"Error stopping consumer: {e}")

        # Wait for in-flight worker threads to finish (up to 5 minutes)
        deadline = time.time() + 300
        while time.time() < deadline:
            with self._in_flight_lock:
                if not self._in_flight:
                    break
            logger.info(f"⏳ Waiting for {len(self._in_flight)} in-flight task(s) to finish...")
            time.sleep(2)

        with self._in_flight_lock:
            remaining = len(self._in_flight)
        if remaining:
            logger.warning(f"⚠️ Timeout waiting for {remaining} in-flight task(s). They may be requeued.")


# ==================== Singleton Instance ====================

mq_service = RabbitMQService()


# ==================== Convenience Functions ====================

def get_mq_service() -> RabbitMQService:
    """Get the singleton MQ service instance."""
    return mq_service
