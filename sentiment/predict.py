import argparse,json
from .inference import Predictor
parser=argparse.ArgumentParser(description='Predict with the saved local sentiment pipeline.')
parser.add_argument('text')
args=parser.parse_args()
try:
    print(json.dumps(Predictor().predict(args.text),indent=2))
except (ValueError,OSError) as exc:
    parser.exit(2,str(exc)+'\n')
