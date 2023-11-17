import os
import pathlib

import sheeprl


if __name__ == '__main__':
    # get the dir of dreamer_vfd where the configs dir is
    dreamer_vfd_dir = pathlib.Path(__file__).parent.resolve()

    # get the directory of sheeprl, where its config dir is
    os.path.abspath(sheeprl.__file__)

    # add os env var so sheeprl will look in our configs dir as well
    os.environ["SHEEPRL_SEARCH_PATH"] = str(os.path.join(dreamer_vfd_dir, "configs"))

    # call dreamer vfd eval method
