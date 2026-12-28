"""Historical two-stage training with stage-2 pretrained initialization."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from train_cli import main
if __name__ == '__main__':
    main(use_pretrained=True)
