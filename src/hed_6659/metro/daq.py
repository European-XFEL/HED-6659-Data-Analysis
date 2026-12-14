"""HED DAQ run-control properties used by the live Metro context."""

from operator import index

RUN_CONTROL = "HED_DAQ_DATA/DM/RUN_CONTROL"
DAQ_STATE = f"{RUN_CONTROL}.state"
PROPOSAL_NUMBER = f"{RUN_CONTROL}.proposalNumber"
RUN_NUMBER = f"{RUN_CONTROL}.runNumber"
ACQUISITION = "view#[by-name]DAQ/acquisition*"


def recording_run(state, proposal, run):
    """Return the DAQ identity only when its recording state and IDs are valid."""
    if not isinstance(state, (str, bytes)) or state not in ("ACQUIRING", b"ACQUIRING"):
        return None
    try:
        # RunManager uses unsigned integral IDs.
        if isinstance(proposal, bool) or isinstance(run, bool):
            return None
        proposal, run = index(proposal), index(run)
    except TypeError:
        return None
    if proposal > 0 and run > 0:
        return proposal, run
