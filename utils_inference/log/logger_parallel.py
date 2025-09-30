from .logger import FTSyncLogger
from rich.console import Console


class FTSyncLoggerParallel(FTSyncLogger):
    """
    In a parallel environment, automatically distinguish the printed contents of different nodes, and the master node can automatically roll-over and store log files.

    use example:

    with FTSyncLoggerParallel("test.log", False, 0):    # global_rank need set to real rank
        print("hello")
    """

    def __init__(
        self,
        filename=None,
        only_master_print=False,
        global_rank=-1,
        console: Console = None,
    ):
        self.rank = global_rank

        super().__init__(
            filename=filename if self.rank == 0 else None,
            prompt=f"[node-{self.rank}]",
            console=console,
            skip_print=only_master_print and self.rank != 0,
        )