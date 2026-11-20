"""Read growing Windows evidence with FILE_SHARE_DELETE as well as read/write."""
from pathlib import Path
import os


def read_bytes(path):
    path=Path(path)
    if os.name!='nt':return path.read_bytes()
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    create=kernel.CreateFileW
    create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    create.restype=wintypes.HANDLE
    handle=create(str(path),0x80000000,0x1|0x2|0x4,None,3,0x80,None)
    if handle==wintypes.HANDLE(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    try:descriptor=msvcrt.open_osfhandle(int(handle),os.O_RDONLY|os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle);raise
    with os.fdopen(descriptor,'rb') as stream:return stream.read()


def read_text(path,encoding='utf8'):return read_bytes(path).decode(encoding)
