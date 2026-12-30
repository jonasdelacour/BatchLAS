# SPDX-License-Identifier: MIT
import pytest

import batchlas as bl

# A vendor-free build has no route for the vendor-only ops (hemm, herk, her2k, complex gram,
# some syr2k/syev/getrf shapes); NoRouteError there is the documented contract. Only that
# exception, and only in a vendor-free build, becomes a skip: anywhere else it still fails.
_VENDOR_FREE = bool(bl.compiled_features().get("vendor_free", False))

# Without a GPU, a kernel that needs 32-wide sub-groups refuses with UnsupportedError. Only that
# refusal, and only where no GPU is present, becomes a skip.
_NO_GPU = all(d["type"] != "gpu" for d in bl.available_devices())


def _documented_refusal(exc):
    if _VENDOR_FREE and isinstance(exc, bl.NoRouteError):
        return "vendor-free"
    if _NO_GPU and isinstance(exc, bl.UnsupportedError) and "no 32-wide sub-groups" in str(exc):
        return "no GPU"
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.when == "call" and report.failed and call.excinfo is not None:
        why = _documented_refusal(call.excinfo.value)
        if why:
            report.outcome = "skipped"
            report.longrepr = (str(item.path), item.location[1] or 0, f"{why}: {call.excinfo.value}")
