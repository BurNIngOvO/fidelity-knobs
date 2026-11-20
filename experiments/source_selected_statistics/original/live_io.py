"""Short metadata reads requesting Windows read/write/delete sharing.

Some file-system/filter configurations still reject replacement while a reader
is open; callers therefore close immediately and writers still need retries.
"""
from __future__ import annotations
import os
from pathlib import Path

def open_shared_read(path):
    if os.name!='nt':return open(path,'rb')
    import ctypes,msvcrt
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    create=kernel.CreateFileW
    create.argtypes=[ctypes.c_wchar_p,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p]
    create.restype=ctypes.c_void_p
    filename=str(Path(path).resolve())
    if len(filename)>=248 and not filename.startswith('\\\\?\\'):
        filename='\\\\?\\UNC\\'+filename[2:] if filename.startswith('\\\\') else '\\\\?\\'+filename
    handle=create(filename,0x80000000,0x1|0x2|0x4,None,3,0x80,None)
    if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    try:fd=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
    except BaseException:
        kernel.CloseHandle.argtypes=[ctypes.c_void_p];kernel.CloseHandle(handle);raise
    return os.fdopen(fd,'rb')

def read_bytes(path):
    with open_shared_read(path) as source:return source.read()

def read_text(path,encoding='utf-8-sig'):
    return read_bytes(path).decode(encoding)
