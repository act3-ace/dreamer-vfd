import os
import sys
import pathlib

# overwrite evaluation to enable test assay organization
# from sheeprl.cli import evaluation
from dreamer_vfd.dreamer_v3_eval.evaluation import evaluation


import dreamer_vfd  # pylint: disable=W0406
# register the dummy dreamer v3 algo so the dv3 eval method can be called
from dreamer_vfd.dreamer_v3_eval import dreamer_v3 as dummy_dv3
# registers our own dv3 eval function
from dreamer_vfd.dreamer_v3_eval import evaluate as dreamer_v3_evaluation  # pylint: disable=W0611


if __name__ == '__main__':
    # get our dreamer_vfd dir where our configs dir is
    dreamer_vfd_dir = pathlib.Path(dreamer_vfd.__file__).parent.resolve()

    # add os env var so sheeprl will look in our configs dir as well
    os.environ["SHEEPRL_SEARCH_PATH"] = str(os.path.join(dreamer_vfd_dir, "configs"))

    # change default config path to our own dreamer v3 eval config
    sys.argv.append("--config-name=dreamer_v3_eval_config")

    # call sheeprl eval fun, import dreamer_v3_eval should register it as the eval method for dv3
    evaluation()  # pylint: disable=E1120
