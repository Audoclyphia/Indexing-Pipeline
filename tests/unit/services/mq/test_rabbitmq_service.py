"""
Unit tests for RabbitMQService with pika fully mocked.

These tests exercise the connection management, message parsing, and publishing
helpers without a live RabbitMQ broker. pika is mocked at import time.
"""
import pytest
from unittest.mock import MagicMock, patch, call

from src.services.messageQueue.rabbitmq.service import RabbitMQService


# ---------- fixtures ----------

@pytest.fixture
def patched_pika():
    """Patch pika before the service uses it."""
    with patch("src.services.messageQueue.rabbitmq.service.pika") as mock_pika:
        # BasicProperties is a callable returning a mock
        mock_pika.BasicProperties = MagicMock()
        mock_pika.URLParameters = MagicMock()
        mock_pika.exceptions.AMQPConnectionError = type(
            "AMQPConnectionError", (Exception,), {})
        mock_pika.adapters.blocking_connection.BlockingChannel = MagicMock
        yield mock_pika


@pytest.fixture
def service(patched_pika):
    """A RabbitMQService with mocked pika and settings."""
    with patch("src.services.messageQueue.rabbitmq.service.get_settings") as gs:
        settings = MagicMock()
        settings.url = "amqp://guest:guest@localhost:5672/"
        settings.heartbeat_seconds = 60
        settings.blocked_connection_timeout_seconds = 300
        settings.input_queue = "audoc_indexing"
        settings.output_queue = "audoc_generation"
        settings.backend_queue = "audoc_backend"
        settings.prefetch_count = 1
        settings.retry_delay_seconds = 5
        settings.publish_retry_count = 3
        gs.return_value.rabbitmq = settings
        svc = RabbitMQService()
    return svc


# ---------- connection ----------

class TestConnect:
    def test_connect_creates_connection_channels_and_declares(self, service, patched_pika):
        conn = MagicMock()
        conn.is_open = True
        patched_pika.BlockingConnection.return_value = conn
        chan = MagicMock()
        conn.channel.return_value = chan

        service.connect()

        patched_pika.BlockingConnection.assert_called_once()
        assert conn.channel.call_count == 2  # consume + publish channel
        # _declare_queues runs on consume channel
        chan.queue_declare.assert_called()
        chan.basic_qos.assert_called_once()

    def test_connect_skips_when_already_open(self, service, patched_pika):
        service.connection = MagicMock()
        service.connection.is_open = True

        service.connect()

        patched_pika.BlockingConnection.assert_not_called()

    def test_connect_reraises_amqp_error(self, service, patched_pika):
        patched_pika.BlockingConnection.side_effect = patched_pika.exceptions.AMQPConnectionError("nope")

        with pytest.raises(patched_pika.exceptions.AMQPConnectionError):
            service.connect()


class TestDisconnect:
    def test_disconnect_closes_channels_and_connection(self, service):
        conn = MagicMock()
        conn.is_open = True
        chan_c = MagicMock()
        chan_c.is_open = True
        chan_p = MagicMock()
        chan_p.is_open = True
        service.connection = conn
        service.consume_channel = chan_c
        service.publish_channel = chan_p

        service.disconnect()

        chan_c.close.assert_called_once()
        chan_p.close.assert_called_once()
        conn.close.assert_called_once()
        assert service.connection is None
        assert service.consume_channel is None
        assert service.publish_channel is None


# ---------- task id extraction ----------

class TestExtractTaskId:
    def _wrapper(self, **kw):
        from src.services.messageQueue.protobuf.generated import documentation_service_pb2 as pb
        w = pb.TaskWrapper()
        for k, v in kw.items():
            getattr(w, k).CopyFrom(v)
        return w

    def test_initialize_task(self):
        from src.services.messageQueue.protobuf.generated import documentation_service_pb2 as pb
        it = pb.InitializeTask()
        it.metadata.task_id = "init-123"
        w = self._wrapper(initialize_task=it)
        assert RabbitMQService._extract_task_id(w) == "init-123"

    def test_update_task(self):
        from src.services.messageQueue.protobuf.generated import documentation_service_pb2 as pb
        ut = pb.UpdateTask()
        ut.metadata.task_id = "upd-456"
        w = self._wrapper(update_task=ut)
        assert RabbitMQService._extract_task_id(w) == "upd-456"

    def test_delete_task(self):
        from src.services.messageQueue.protobuf.generated import documentation_service_pb2 as pb
        dt = pb.DeleteTask()
        dt.metadata.task_id = "del-789"
        w = self._wrapper(delete_task=dt)
        assert RabbitMQService._extract_task_id(w) == "del-789"

    def test_multi_agent_task(self):
        from src.services.messageQueue.protobuf.generated import documentation_service_pb2 as pb
        mt = pb.MultiAgentTask()
        mt.task_id = "ma-000"
        w = self._wrapper(multi_agent_task=mt)
        assert RabbitMQService._extract_task_id(w) == "ma-000"

    def test_no_task_set_returns_unknown(self):
        from src.services.messageQueue.protobuf.generated import documentation_service_pb2 as pb
        w = pb.TaskWrapper()
        assert RabbitMQService._extract_task_id(w) == "unknown"


# ---------- task wrapper parsing ----------

class TestParseTaskWrapper:
    def test_valid_bytes(self, service):
        from src.services.messageQueue.protobuf.generated import documentation_service_pb2 as pb
        it = pb.InitializeTask()
        it.metadata.task_id = "x"
        w = pb.TaskWrapper()
        w.initialize_task.CopyFrom(it)
        body = w.SerializeToString()

        result = service._parse_task_wrapper(body)
        assert result.initialize_task.metadata.task_id == "x"

    def test_invalid_bytes_raises_decode_error(self, service):
        """Garbage bytes raise a protobuf DecodeError."""
        from google.protobuf.message import DecodeError
        with pytest.raises(DecodeError):
            service._parse_task_wrapper(b"not-protobuf")


# ---------- publish with retry ----------

class TestPublishWithRetry:
    def test_publishes_first_attempt_returns_true(self, service):
        service.publish_channel = MagicMock()

        ok = service._publish_with_retry(
            exchange="", routing_key="q", body=b"x",
            properties=MagicMock(), max_retries=3, delay=0)

        assert ok is True
        service.publish_channel.basic_publish.assert_called_once()

    def test_retries_on_failure_then_raises(self, service):
        chan = MagicMock()
        chan.basic_publish.side_effect = RuntimeError("down")
        service.publish_channel = chan
        service.connection = MagicMock(is_open=True)
        # Stub _ensure_connected so it doesn't recreate channels / connect
        service._ensure_connected = MagicMock()
        service.disconnect = MagicMock()

        with pytest.raises(RuntimeError):
            service._publish_with_retry(
                exchange="", routing_key="q", body=b"x",
                properties=MagicMock(), max_retries=2, delay=0)

        assert chan.basic_publish.call_count == 1


class TestPublishResult:
    def test_calls_publish_with_retry_with_output_queue(self, service):
        service._publish_with_retry = MagicMock(return_value=True)
        result = MagicMock()
        result.SerializeToString.return_value = b"serialized"
        result.task_id = "t1"
        result.status = 1

        ok = service.publish_result(result, correlation_id="c1")

        assert ok is True
        service._publish_with_retry.assert_called_once()
        kwargs = service._publish_with_retry.call_args.kwargs
        assert kwargs["routing_key"] == "audoc_generation"
        assert kwargs["body"] == b"serialized"


class TestPublishStateUpdate:
    def test_constructs_state_update_and_publishes_to_backend(self, service):
        service._publish_with_retry = MagicMock(return_value=True)

        ok = service.publish_state_update(repo_id="r1", state=1)

        assert ok is True
        service._publish_with_retry.assert_called_once()
        kwargs = service._publish_with_retry.call_args.kwargs
        assert kwargs["routing_key"] == "audoc_backend"
        # body is a serialized RepositoryStateUpdate
        from src.services.messageQueue.protobuf.generated import documentation_service_pb2 as pb
        upd = pb.RepositoryStateUpdate()
        upd.ParseFromString(kwargs["body"])
        assert upd.repo_id == "r1"
        assert upd.state == 1


class TestStopConsuming:
    def test_sets_flag_and_stops_channel(self, service):
        service.consume_channel = MagicMock(is_open=True)

        service.stop_consuming()

        assert service._is_consuming is False
        service.consume_channel.stop_consuming.assert_called_once()

    def test_no_channel_no_error(self, service):
        service.consume_channel = None
        # Should not raise
        service.stop_consuming()
        assert service._is_consuming is False
