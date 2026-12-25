"""Mesure de RAM sous Windows sans psutil : l'arbre complet du processus observe.

Important : depuis Python 3.13, `venv/Scripts/python.exe` est un **redirecteur** qui enfante
l'interprete reel. Mesurer seulement le pid demande renvoie ~4 MiB (le shim) et masquerait
complètement les ~1,2 Go reellement occupes par torch + le modele d'embedding.

Les chiffres produits ici sont donc des releves d'observation, pas des estimations :
`peak_total_mib` = plus haut cumul (parent + enfants) parmi tous les echantillons.
"""
import ctypes
import threading
import time
from pathlib import Path

TH32CS_SNAPPROCESS = 0x00000002
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


class PROCESSENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32),
                ("th32ProcessID", ctypes.c_uint32), ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", ctypes.c_uint32), ("cntThreads", ctypes.c_uint32),
                ("th32ParentProcessID", ctypes.c_uint32), ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", ctypes.c_uint32), ("szExeFile", ctypes.c_char * 260)]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def processes():
    """(pid, ppid) de toutes les vivants."""
    kernel32 = ctypes.windll.kernel32
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap in (0, -1):
        return []
    entry = PROCESSENTRY32()
    entry.dwSize = ctypes.sizeof(PROCESSENTRY32)
    rows = []
    try:
        if kernel32.Process32First(snap, ctypes.byref(entry)):
            rows.append((entry.th32ProcessID, entry.th32ParentProcessID))
            while kernel32.Process32Next(snap, ctypes.byref(entry)):
                rows.append((entry.th32ProcessID, entry.th32ParentProcessID))
    finally:
        kernel32.CloseHandle(snap)
    return rows


def family(root_pid):
    """Le processus demande et toute sa descendance."""
    rows = processes()
    children = {}
    for pid, ppid in rows:
        children.setdefault(ppid, []).append(pid)
    seen, stack = set(), [root_pid]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, []))
    return sorted(seen)


def memory_mib(pid):
    """(working_set, peak_working_set, private) en MiB pour un pid, ou None."""
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    try:
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return (round(counters.WorkingSetSize / 1048576, 1),
                round(counters.PeakWorkingSetSize / 1048576, 1),
                round(counters.PagefileUsage / 1048576, 1))
    finally:
        kernel32.CloseHandle(handle)


def sample(root_pid):
    """Cumul RAM de l'arbre, avec le detail par processus."""
    detail = {}
    for pid in family(root_pid):
        m = memory_mib(pid)
        if m:
            detail[pid] = m
    if not detail:
        return None
    return {"total_working_set": round(sum(v[0] for v in detail.values()), 1),
            "max_peak_working_set": round(max(v[1] for v in detail.values()), 1),
            "total_private": round(sum(v[2] for v in detail.values()), 1),
            "processes": len(detail),
            "detail": {str(p): v for p, v in detail.items()}}


class RamWatcher:
    """Echantillonne la RAM d'un arbre de processus jusqu'a `stop()`."""

    def __init__(self, root_pid, interval=0.5):
        self.pid, self.interval = root_pid, interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            s = sample(self.pid)
            if s:
                self.samples.append(s)
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3)
        return self.summary()

    def summary(self):
        if not self.samples:
            return {"peak_total_working_set_mib": None, "samples": 0}
        return {"peak_total_working_set_mib": max(s["total_working_set"] for s in self.samples),
                "peak_single_process_mib": max(s["max_peak_working_set"] for s in self.samples),
                "peak_private_mib": max(s["total_private"] for s in self.samples),
                "final_total_working_set_mib": self.samples[-1]["total_working_set"],
                "max_processes_in_tree": max(s["processes"] for s in self.samples),
                "samples": len(self.samples)}


if __name__ == "__main__":
    import json
    import subprocess
    import sys

    project = Path(__file__).resolve().parents[1]
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(4)"], cwd=str(project))
    time.sleep(1.5)
    print("arbre :", family(proc.pid))
    print("releve :", json.dumps(sample(proc.pid), ensure_ascii=False)[:400])
    proc.terminate()
    sys.exit(0)
