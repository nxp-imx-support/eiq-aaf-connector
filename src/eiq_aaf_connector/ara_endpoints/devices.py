# Copyright 2025-2026 NXP
#
# NXP Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

from optimum.ara.api.core import Core
from optimum.ara.configuration_utils import AraConfig, InterfaceType

from ..config.LoggerConfig import get_logger
from ..model_manager.ModelManager import ModelManager
from ..models.models import (
    AraDeviceInfo,
    DeviceMemoryInfo,
    DeviceModelInfo,
    DevicesResponse,
)

logger = get_logger(__name__)

ARA_SOCKET_PATH = "/var/run/proxy.sock"


def _human_readable_size(size_bytes: int) -> str:
    """Convert bytes to human-readable format."""
    h_size_bytes = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(h_size_bytes) < 1024.0:
            return f"{h_size_bytes:.2f} {unit}"
        h_size_bytes /= 1024
    return f"{h_size_bytes:.2f} PB"


def _get_core_from_models(model_manager: ModelManager | None):
    """Try to get an existing Core from loaded models."""
    if model_manager is None:
        return None
    
    for model in model_manager.models.values():
        if hasattr(model, 'model') and model.model is not None and hasattr(model.model, 'core'):
            return model.model.core
    
    return None


def _create_temporary_core() -> Core | None:
    """Create a temporary Core for querying device information."""
    try:
        config = AraConfig(
            interface_type=InterfaceType.SOCKET,
            interface_socket_file=ARA_SOCKET_PATH,
            dvm_path=""
        )
        return Core(model_path=".", config=config)
    except Exception as e:
        logger.warning(f"Failed to connect to ARA runtime: {e}")
        return None


def _get_endpoint_models(
    model_manager: ModelManager | None,
    device_count: int
) -> dict[int, list[DeviceModelInfo]]:
    """Build mapping of endpoint_id -> loaded models."""
    endpoint_models: dict[int, list[DeviceModelInfo]] = {i: [] for i in range(device_count)}
    
    if model_manager is None:
        return endpoint_models
    
    for model_name, llm in model_manager.models.items():
        if not llm.ready:
            continue
        
        endpoint_id = getattr(llm, 'ara_endpoint', None) or 0
        if hasattr(llm, 'model') and llm.model is not None and hasattr(llm.model, 'core'):
            endpoint_id = getattr(llm.model.core, 'llm_endpoint_id', endpoint_id)
        
        if endpoint_id in endpoint_models:
            endpoint_models[endpoint_id].append(
                DeviceModelInfo(
                    name=model_name,
                    type=getattr(llm, 'model_type', 'text'),
                    ready=llm.ready
                )
            )
    
    return endpoint_models


def _build_memory_info(stats) -> DeviceMemoryInfo | None:
    """Build DeviceMemoryInfo from DRAM statistics."""
    try:
        free_bytes = stats.ep_total_free_size
        total_bytes = stats.ep_total_dram_size
        used_bytes = stats.ep_total_dram_occupancy_size
        
        utilization = (used_bytes / total_bytes * 100) if total_bytes > 0 else 0.0
        
        return DeviceMemoryInfo(
            total_bytes=total_bytes,
            used_bytes=used_bytes,
            free_bytes=free_bytes,
            total_human=_human_readable_size(total_bytes),
            used_human=_human_readable_size(used_bytes),
            free_human=_human_readable_size(free_bytes),
            utilization_percent=round(utilization, 2)
        )
    except Exception as e:
        logger.warning(f"Failed to parse memory stats: {e}")
        return None


def get_devices_info(model_manager: ModelManager | None) -> DevicesResponse:
    """
    Get information about available ARA devices.
    
    Args:
        model_manager: The model manager instance, or None if not available.
        
    Returns:
        DevicesResponse containing device count and device information.
    """
    # Try to get core from loaded model, otherwise create temporary one
    core = _get_core_from_models(model_manager)
    temp_core = None
    
    if core is None:
        temp_core = _create_temporary_core()
        if temp_core is None:
            return DevicesResponse(device_count=0, devices=[])
        core = temp_core
    
    try:
        endpoint_list = core.get_endpoint_list()
        dram_stats = core.get_endpoint_dram_stats()
        
        device_count = len(endpoint_list) if endpoint_list else 0
        endpoint_models = _get_endpoint_models(model_manager, device_count)
        
        devices: list[AraDeviceInfo] = []
        for device_id in range(device_count):
            memory_info = None
            
            if dram_stats is not None and device_id < len(dram_stats):
                memory_info = _build_memory_info(dram_stats[device_id])
            
            devices.append(
                AraDeviceInfo(
                    device_id=device_id,
                    memory=memory_info,
                    loaded_models=endpoint_models.get(device_id, [])
                )
            )
        
        return DevicesResponse(device_count=device_count, devices=devices)
    
    finally:
        if temp_core is not None:
            del temp_core
