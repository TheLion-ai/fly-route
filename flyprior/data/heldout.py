"""The held-out guard (SPEC section 5.2). Test data loads only for `final=True` and only
while the run record's write-once field is still empty. Since 4 Nov the freeze lock is not
required (the freeze is opt-in)."""


class TestGuard:
    __test__ = False  # not a pytest class

    @staticmethod
    def check(final: bool, record, field: str = "test") -> None:
        if not final:
            raise PermissionError(
                "test data needs final=True; only scripts/evaluate_final.py passes it"
            )
        if record is None:
            raise PermissionError("test data needs the run record it will be written to")
        holder = (record.get("segmentation") or {}) if field == "pet_miou" else record
        if holder.get(field) is not None:
            raise PermissionError(
                f"{record.get('run_id')}: `{field}` already written; test sets are touched once"
            )
