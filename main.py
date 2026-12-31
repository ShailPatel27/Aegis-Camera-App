import multiprocessing
import os
from pathlib import Path
import sys
import tempfile


def main():
    multiprocessing.freeze_support()
    test = "--self-test" in sys.argv
    if test:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        work = Path(tmp.name)
    elif getattr(sys, "frozen", False):
        work = Path(os.environ["LOCALAPPDATA"]) / "Aegis Camera"
    else:
        work = Path(__file__).resolve().parent
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    (work / "data" / "ultralytics").mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(work / "data" / "ultralytics")
    if test:
        from app.diagnostics import self_test
        try:
            self_test()
        finally:
            os.chdir(Path(sys.executable).parent)
            tmp.cleanup()
        return
    from app.main import run_app
    run_app()


if __name__ == "__main__":
    main()
