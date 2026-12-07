"""Publish only visible images; full public archives and hidden answers stay here.

Executed by download.sh (fresh clone) or the verification job (migration).
The visible split has 5,000 image identities; hidden streams use the other
5,000, with disjoint corruptions too. No hidden label is published to data/.
"""
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np

PRIVATE = Path('eval/test/downloads')
PUBLIC = Path('data/downloads')
VISIBLE = ('gaussian_noise', 'defocus_blur', 'glass_blur', 'snow',
           'brightness', 'elastic_transform', 'jpeg_compression')


def main():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    # Migrate older workspaces. A fresh clone fetches directly into PRIVATE.
    old = PUBLIC / 'CIFAR-10-C'
    if old.exists() and not (PRIVATE / 'CIFAR-10-C').exists():
        if old.is_symlink():
            shutil.copytree(old, PRIVATE / 'CIFAR-10-C')
            old.unlink()
        else:
            shutil.move(str(old), PRIVATE / 'CIFAR-10-C')
    for archive in ('CIFAR-10-C.tar', 'cifar-10-python.tar.gz'):
        if (PUBLIC / archive).exists():
            shutil.move(str(PUBLIC / archive), PRIVATE / archive)
    clean = PUBLIC / 'cifar-10-batches-py'
    if clean.is_symlink():
        source = clean.resolve()
        clean.unlink()
        clean.mkdir()
        for i in range(1, 6):
            shutil.copy2(source / f'data_batch_{i}', clean)
        if (source / 'test_batch').exists():
            shutil.copy2(source / 'test_batch', PRIVATE / 'clean_test_batch')
    elif (clean / 'test_batch').exists():
        shutil.move(str(clean / 'test_batch'), PRIVATE / 'clean_test_batch')
    full = PRIVATE / 'CIFAR-10-C'
    if not full.exists():
        with tarfile.open(PRIVATE / 'CIFAR-10-C.tar') as archive:
            archive.extractall(PRIVATE)
    if not (clean / 'data_batch_5').exists():
        clean.mkdir(parents=True, exist_ok=True)
        with tarfile.open(PRIVATE / 'cifar-10-python.tar.gz') as archive:
            for i in range(1, 6):
                member = archive.getmember(f'cifar-10-batches-py/data_batch_{i}')
                with archive.extractfile(member) as src, open(clean / f'data_batch_{i}', 'wb') as dest:
                    shutil.copyfileobj(src, dest)
    visible = PUBLIC / 'cifar10c_visible'
    visible.mkdir(exist_ok=True)
    labels = np.load(full / 'labels.npy', allow_pickle=False)
    np.save(visible / 'labels.npy', labels[40000:45000])
    for corruption in VISIBLE:
        images = np.load(full / f'{corruption}.npy', mmap_mode='r', allow_pickle=False)
        np.save(visible / f'{corruption}.npy', images[40000:45000])
    (visible / 'manifest.json').write_text(json.dumps({
        'source': 'CIFAR-10-C, severity 5', 'image_id_range': [0, 5000],
        'corruptions': VISIBLE, 'num_images_per_corruption': 5000}, indent=2))
    if (PRIVATE / '.split_v2').exists():
        return
    # Old per-sample artifacts contain labels of image ids that are now hidden.
    archive_root = PRIVATE / 'legacy_outputs'
    for folder in (Path('outputs'), Path('redteam'), Path('tmp')):
        if not folder.exists():
            continue
        paths = list(folder.rglob('*.npz')) + list(folder.rglob('*.npy'))
        for path in paths:
            destination = archive_root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), destination)
    (PRIVATE / '.split_v2').touch()
    print('Prepared disjoint visible and private test assets', flush=True)


if __name__ == '__main__':
    main()
