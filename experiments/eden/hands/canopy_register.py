"""Rebuild the read-only plan manifests in a fresh reproduction."""
from canopy_base import OUT,ROOT,PLAN,CODE,snapshot,check_snapshot


def register():
    check_snapshot(PLAN)
    check_snapshot(CODE)
    for label in ("supplement","order","witness"):
        pre = OUT/(label+"-plan.sha256")
        if not pre.exists():
            snapshot(pre,[ROOT/("CANOPY-"+label.upper()+".md"),CODE])
        check_snapshot(pre)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    register()
