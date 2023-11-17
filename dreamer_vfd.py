import os
import pathlib

from sheeprl.cli import run
import dreamer_vfd  # pylint: disable=W0406


if __name__ == '__main__':
    dreamer_vfd_dir = pathlib.Path(dreamer_vfd.__file__).parent.resolve()
    # add os env var so sheeprl will look in our configs dir as well
    os.environ["SHEEPRL_SEARCH_PATH"] = str(os.path.join(dreamer_vfd_dir, "configs"))
    run()  # pylint: disable=E1120
