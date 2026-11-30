#!/gpfs/exfel/sw/software/mambaforge/22.11/envs/hexrd/bin/python
#/gpfs/exfel/exp/HED/202405/p006659/usr/Software/tmichela/venv_online/bin/python

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from kafka import KafkaConsumer

from hed_6659.visar import save_visar_run
from hed_6659.xrd.varex import XRDProcessor


logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# TODO class to handle generating output directories
# TODO instantiate poni and projection objections upfront
# TODO how to handle calibration file updates?

PROPOSAL_NUMBER = 6746

ROOT_PATH = Path('/gpfs/exfel/exp/HED/202405/p006659/usr/Software/tmichela')
VISAR_CONFIG = ROOT_PATH / 'calibration_6659.toml'
PONI = ROOT_PATH / 'fake_instrument.poni'  #pyFAI.load('')
HEXRD_SOURCE = ROOT_PATH / 'calibration.hexrd'
HEXRD_TARGET = ROOT_PATH / 'fake_instrument.hexrd'
# HEXRD_PROJECTION = Projection(HEXRD_SOURCE, HEXRD_TARGET)

OUTPUT = Path('/scratch/tmichela')


kafka_brokers = ['exflwgs06:9091']
kafka_topics = ['test.euxfel.hed.daq']
kafka_events = ['daq_run_complete']

# conns = KafkaConsumer(
#     *kafka_topics,
#     bootstrap_servers=kafka_brokers
# )


def _process_varex(proposal, run):
    try:
        xrd = XRDProcessor(proposal, run, str(HEXRD_SOURCE), str(HEXRD_TARGET), str(PONI), OUTPUT / "VAREX")
        xrd.process()
    except Exception:
        log.warning('XRD processing failed', exc_info=True)
        return None, 'VAREX', False
    return None, 'VAREX', True


def process(proposal, run):
    with ProcessPoolExecutor(max_workers=2) as executor:
        visar = executor.submit(
            save_visar_run, proposal, run, VISAR_CONFIG, OUTPUT / "VISAR"
        )
        varex = executor.submit(_process_varex, proposal, run)
        visar.result()
        _, name, success = varex.result()
        log.info("%s processing %s", name, "succeeded" if success else "failed")


# for record in conns:
#     message = json.loads(record.value)
#     event = message.get('event')

#     if event in kafka_events:
#         proposal = int(message['proposal'])
#         run = int(message['run'])

#         if proposal != PROPOSAL_NUMBER:
#             # ignore messages if they are not for your proposal
#             continue

#         # start your processing here
#         log.info(f'new run: p{proposal} - r{run}')
#         process(proposal, run)


if __name__ == '__main__':
    import sys
    proposal, run, output = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]

    OUTPUT = Path(output) / f'r{run:04}'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "VISAR").mkdir(exist_ok=True)
    (OUTPUT / "VAREX").mkdir(exist_ok=True)

    process(proposal, run)
