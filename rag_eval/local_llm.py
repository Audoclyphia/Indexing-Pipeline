import os
import logging
import asyncio
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

class AsyncChatHuggingFace(ChatHuggingFace):
    """
    A wrapper around ChatHuggingFace that implements _agenerate
    by running the synchronous _generate method in a separate thread.
    This prevents the synchronous HuggingFacePipeline from blocking
    the asyncio event loop, which is required by Ragas.
    """
    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Run the synchronous generation in a thread pool
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._generate(messages, stop, run_manager, **kwargs)
        )

_local_llm_instance = None

def get_local_llm():
    global _local_llm_instance
    if _local_llm_instance is not None:
        return _local_llm_instance
        
    model_id = os.environ.get("LOCAL_HF_MODEL", "Qwen/Qwen2.5-3B-Instruct")
    logger.info(f"Loading local Hugging Face model: {model_id}")
    
    try:
        import torch
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    except ImportError:
        torch_dtype = "auto"

    llm = HuggingFacePipeline.from_model_id(
        model_id=model_id,
        task="text-generation",
        model_kwargs={
            "device_map": "auto", 
            "torch_dtype": torch_dtype,
            "trust_remote_code": True
        },
        pipeline_kwargs={
            "max_new_tokens": 1024, 
            "temperature": 0.1,
            "do_sample": True,
            "return_full_text": False
        },
    )
    
    _local_llm_instance = AsyncChatHuggingFace(llm=llm)
    return _local_llm_instance
