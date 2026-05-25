"""
Indexing Pipeline Worker

Consumes tasks from RabbitMQ (from GitHub backend) and processes them
through the indexing pipeline, then publishes results for the Multi-Agents service.
"""

import sys
import os

# Prevent Python from creating __pycache__ / .pyc files
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import logging
import signal
from typing import Dict, Any, Optional

from src.services.messageQueue import get_mq_service, RabbitMQService
from src.schemas.entities.task import DocumentationTask
from src.schemas.enums.task_type import TaskStatus, TaskType
from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph

from src.pipeline.orchestrator import Orchestrator

from src.schemas.entities.indexing_result import IndexingResult

# from src.core.observability import benchmark, collector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def process_delete_task(task: DocumentationTask) -> Optional[Dict[str, Any]]:
    """Delete repository or project nodes from the knowledge graph."""
    repo_id = task.delete_repo_id
    project_id = task.project_id

    logger.info(
        "Processing delete task",
        extra={"project_id": project_id, "repo_id": repo_id, "delete_project": task.delete_project}
    )

    if not repo_id and not task.delete_project:
        raise ValueError("Delete task missing repo_id or delete_project flag")

    kg = Neo4jKnowledgeGraph()
    if repo_id:
        kg.delete_repo(repo_id, project_id=project_id or None)
        logger.info(f"Deleted KG data for repo {repo_id} (project: {project_id})")
    elif task.delete_project:
        if not project_id:
            raise ValueError("Delete project task requires project_id")
        kg.delete_project(project_id)
        logger.info(f"Deleted KG data for project {project_id}")

    indexing_result = IndexingResult(
        project_id=project_id or "",
        repo_id=repo_id or "",
        added=[],
        modified=[],
        deleted=[],
        code_files=[],
    )

    return {
        "status": TaskStatus.COMPLETED,
        "task_id": str(task.task_id),
        "message": "Delete completed successfully",
        "result": indexing_result,
    }

# @benchmark("task_processing")
def process_task(task: DocumentationTask) -> Optional[Dict[str, Any]]:
    """
    Process a documentation task through the indexing pipeline.
    
    Args:
        task: The documentation task to process
        
    Returns:
        Result dict with status and any generated data
    """
    repo_name = task.repository.full_name if getattr(task, 'repository', None) else "unknown"
    logger.info(f"📥 Processing task: {task.task_id}")
    logger.info(f"   Repository: {repo_name}")
    logger.info(f"   Task type: {task.metadata.task_type}")
    
    try:
        if task.metadata.task_type == TaskType.DELETE:
            return process_delete_task(task)

        orchestrator = Orchestrator(task)
        orchestrator.run()
        
        # Export benchmark results after processing
        # collector.export_results(f"benchmark_{task.task_id}.json")
        
        logger.info(f"✅ Task {task.task_id} processed successfully")
                
        indexing_result = IndexingResult(
            project_id=task.project_id,
            repo_id=orchestrator.repo_id,
            added=orchestrator.added_nodes,
            modified=orchestrator.modified_nodes,
            deleted=orchestrator.deleted_nodes,
            code_files=orchestrator.code_files,
        )
        
        return {
            "status": TaskStatus.COMPLETED,
            "task_id": str(task.task_id),
            "message": "Indexing completed successfully",
            "result": indexing_result
        }
        
    except Exception as e:
        logger.error(f"❌ Task {task.task_id} failed: {e}")
        return {
            "status": TaskStatus.FAILED,
            "task_id": str(task.task_id),
            "error": str(e)
        }


def main():
    """Main entry point for the worker."""
    logger.info("🚀 Starting Indexing Pipeline Worker...")
    
    # Get RabbitMQ service
    mq_service = get_mq_service()
    
    # Setup graceful shutdown
    def signal_handler(sig, frame):
        logger.info("🛑 Shutdown signal received, stopping worker...")
        mq_service.disconnect()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # Connect to RabbitMQ
        mq_service.connect()
        
        # Start consuming tasks
        logger.info("👂 Listening for tasks...")
        mq_service.start_consuming(process_task)
        
    except KeyboardInterrupt:
        logger.info("🛑 Worker stopped by user")
    except Exception as e:
        logger.error(f"❌ Worker error: {e}")
        raise
    finally:
        mq_service.disconnect()


if __name__ == "__main__":
    main()