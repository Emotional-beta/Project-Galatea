"""Register the read-only comparisons. On an existing run these are integrity checks."""
from glimpse_base import OUT,ROOT,CODE,snapshot,check_snapshot


def register():
    check_snapshot(CODE)
    for label in ("readings","boundary"):
        design = OUT/(label+"-plan.sha256")
        source = ROOT/("GLIMPSE-"+label.upper()+".md")
        if not design.exists():
            snapshot(design,[CODE,source])
        check_snapshot(design)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    register()
