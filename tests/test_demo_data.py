import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from config import update_config
from data_loader import get_loader
from misc.options import base_parser
from misc.utils import distributed

ROOT = Path(__file__).resolve().parents[1]
FLAGS = [
    '--FAN',
    '--EYEGLASSES',
    '--GENDER',
    '--EARRINGS',
    '--HAT',
    '--BANGS',
    '--HAIR',
    '--TRAIN_MASK',
    '--MOD',
    '--SPLIT_STYLE',
]


def options(mode: str, *extra: str) -> Namespace:
    args = ['main.py', '--GPU=NO_CUDA', f'--mode={mode}', *FLAGS, *extra]
    with patch.object(sys, 'argv', args):
        config = base_parser()
    config.dist = distributed()
    config.GPU = [-1]
    config.num_workers = 0
    config.batch_size = 1
    return update_config(config)


def prepare_data() -> None:
    root = Path('data/CelebA_HQ')
    images = root / 'celeba-256'
    masks = root / 'celeba-mask-256'
    images.mkdir(parents=True)
    masks.mkdir()
    (root / 'list_attr_celeba.txt').write_text(
        '2\nMale Eyeglasses Bald Bangs Wearing_Earrings Wearing_Hat\n'
        'a.jpg 1 -1 1 -1 1 -1\nb.jpg -1 1 -1 1 -1 1\n',
        encoding='utf-8',
    )
    for split, name in [('train', 'a'), ('val', 'b')]:
        index = Path('data/celeba_hq') / split
        for group in ('male', 'female'):
            (index / group).mkdir(parents=True)
        group = 'male' if split == 'train' else 'female'
        (index / group / f'{name}.jpg').touch()
        Image.new('RGB', (8, 8), 'blue').save(images / f'{name}.jpg')
        Image.new('L', (8, 8), color=1).save(masks / f'{name}.png')


class DemoDataTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)

    def test_demo_has_all_six_domains_without_training_files(self) -> None:
        loader = get_loader(options('demo'), verbose=True)
        self.assertEqual(list(loader), [])
        self.assertEqual(
            list(loader.dataset.parent_attrs),
            [
                'Gender',
                'Eyeglasses',
                'Hair',
                'Bangs',
                'Earrings',
                'Hat',
            ],
        )
        self.assertEqual(len(loader.dataset.selected_attrs), 12)
        self.assertFalse(Path('data').exists())

    def test_demo_and_training_agree_on_labels_and_order(self) -> None:
        demo = get_loader(options('demo')).dataset
        prepare_data()
        train = get_loader(options('train')).dataset
        self.assertEqual(train.attr2idx, demo.attr2idx)
        self.assertEqual(train.parent_attrs, demo.parent_attrs)
        self.assertEqual(train.filenames, ['a.jpg'])
        sample = train[0]
        self.assertEqual(
            sample.label.tolist(), [1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0]
        )
        self.assertEqual(sample.image.shape, (19, 256, 256))
        self.assertEqual(sample.mask.shape, (3, 256, 256))
        val = get_loader(options('val')).dataset
        self.assertEqual(val.filenames, ['b.jpg'])
        self.assertEqual(
            val[0].label.tolist(), [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1]
        )

    def test_custom_attribute_order_does_not_need_data(self) -> None:
        config = options('demo', '--ATTR=eyeglasses')
        self.assertEqual(
            get_loader(config).dataset.selected_attrs,
            ['NOT_Eyeglasses', 'Eyeglasses'],
        )

    def test_evaluation_and_training_require_labels(self) -> None:
        for mode in ('train', 'val', 'test', 'demo'):
            with self.subTest(mode=mode):
                flags = ['--EVAL'] if mode == 'demo' else []
                config = options(mode, *flags)
                with self.assertRaisesRegex(
                    FileNotFoundError, 'list_attr_celeba.txt'
                ):
                    get_loader(config)

    def test_evaluation_still_needs_the_split(self) -> None:
        prepare_data()
        Path('data/celeba_hq/train/male').rename('elsewhere')
        with self.assertRaisesRegex(FileNotFoundError, 'train/male'):
            get_loader(options('demo', '--EVAL'))

    def test_bad_labels_explain_the_expected_format(self) -> None:
        prepare_data()
        Path('data/CelebA_HQ/list_attr_celeba.txt').write_text('2\n')
        with self.assertRaisesRegex(ValueError, 'attribute names'):
            get_loader(options('train'))

    def test_local_file_check_preserves_archive_and_lists_gaps(self) -> None:
        script = 'download_weights.sh'
        shutil.copyfile(ROOT / script, script)
        archive = Path('pretrained_models.zip')
        archive.write_bytes(b'keep')
        paths = [
            Path('metrics/segmentation_weights.pth'),
            *(
                Path('models/pretrained_models') / name
                for name in (
                    'smileSEM_G_ema.pth',
                    'smileSEM_F_ema.pth',
                    'smileSEM_S_ema.pth',
                    'smileSYN_256.pth',
                    'wing.ckpt',
                    'attribute_rgb_male_female_eyeglasses_hair_bangs_earrings_hat.pth',
                )
            ),
        ]
        command = ['bash', script]
        missing = subprocess.run(
            command, capture_output=True, text=True, check=False
        )
        self.assertEqual(missing.returncode, 1)
        for path in paths:
            self.assertIn(str(path), missing.stderr)
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b'synthetic')
        ready = subprocess.run(
            command, capture_output=True, text=True, check=False
        )
        self.assertEqual(ready.returncode, 0, ready.stderr)
        self.assertIn('unverified', ready.stdout)
        paths[0].write_bytes(b'')
        partial = subprocess.run(
            command, capture_output=True, text=True, check=False
        )
        self.assertEqual(partial.returncode, 1)
        self.assertIn(str(paths[0]), partial.stderr)
        self.assertNotIn(str(paths[1]), partial.stderr)
        self.assertEqual(archive.read_bytes(), b'keep')
