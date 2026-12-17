"""Handle timeouts between the live Metro worker stages."""

# Metro resolves the annotations as data paths.
# ruff: noqa: F821

from math import isfinite

from metropc.context import View, ViewGroup

TRANSFER_TIMEOUT = "view#[by-name]Metro/transferTimeout*"


class LiveTransfers(ViewGroup):
    """Track events Metro suppresses even though it runs their reduce views."""

    def __init__(self, timeout):
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("transfer_timeout_s must be positive and finite")
        self.timeout = timeout
        self.drops = {"pool": 0, "reduce": 0}
        self.last_drop = "No transfer timeouts"
        super().__init__(prefix="Metro/")

    @View.Compute(name="Metro/poolReceived", hidden=True)
    def received(self, context: "internal#context"):
        # StageContext initializes the limit after loading the context.
        context.max_transfer_time = self.timeout
        return True

    @View.Compute_Reduce(name="Metro/transferTimeout", hidden=True)
    def transfer_timeout(
        self,
        context: "internal#context",
        tid: "internal#train_id",
        departure: "internal#pool_departure",
        arrival: "internal#reduce_arrival",
        received: "Metro/poolReceived" = None,
    ):
        # Metro checked this event against the previous limit before running
        # any views. A pool timeout strips all inputs including poolReceived.
        overdue = arrival - departure > context.max_transfer_time
        context.max_transfer_time = self.timeout
        if received and not overdue:
            return None
        stage = "reduce" if received else "pool"
        self.drops[stage] += 1
        self.last_drop = f"Last timeout at {stage} on train {tid}"
        return stage

    @View.Scalar_Reduce(name="Metro/transferStatus")
    def status(self, _timeout: "Metro/transferTimeout" = None):
        return (
            f"Pool timeouts {self.drops['pool']} · Reduce timeouts {self.drops['reduce']}"
            f"<br>{self.last_drop} · Limit {self.timeout:g} s"
        )
