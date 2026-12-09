"""nogate_run_na.py — the same as nogate_run.py since 2026-12-05 04:04 EST; kept so that an earlier command still runs.

The new wording of an unavailable item ("This test is not available.", na_wording.py) was first switched on by this
launcher. Amber then asked for it in every environment ("to all env first, so that we do not make same change again
and aginst"): it is the default of nogate_run.py now, and `LAUNCHER=nogate_run_na.py` adds nothing.

    COURSE_NOTICE=1 LAUNCHER=nogate_run_na.py ...   = LAUNCHER=nogate_run_course.py ...   (course_notice.py on)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

if os.environ.get("COURSE_NOTICE"):
    import nogate_run_course as _course      # noqa: E402  switches course_notice on (and the scripted doctor, if asked)
    N = _course.N
else:
    import nogate_run as N                   # noqa: E402
import na_wording                            # noqa: E402

na_wording.switch_on(N)

if __name__ == "__main__":
    sys.exit(N.main())
