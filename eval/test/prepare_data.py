"""Publish only visible images; full public archives and hidden answers stay here.

Executed by download.sh (fresh clone) or the verification job (migration).
The visible split has 5,000 image identities; hidden streams use the other
5,000, with disjoint corruptions too. No hidden label is published to data/.

Uses only the Python standard library (no numpy), so download.sh runs with a
plain python3 on a fresh node.  The visible .npy files are byte-identical to
``np.save(path, full_array[40000:45000])``.
"""
import ast
import json
import shutil
import struct
import tarfile
from pathlib import Path

PRIVATE = Path('eval/test/downloads')
PUBLIC = Path('data/downloads')
VISIBLE = ('gaussian_noise', 'defocus_blur', 'glass_blur', 'snow',
           'brightness', 'elastic_transform', 'jpeg_compression')


GROWTH_AXIS_MAX_DIGITS = 21   # numpy's in-place growth padding (numpy.lib.format)


def _npy_layout(path):
    """(header dict, byte offset of the data) of a C-order .npy file."""
    with open(path, 'rb') as fh:
        prefix = fh.read(8)
        if prefix[:6] != b'\x93NUMPY':
            raise ValueError(f'{path}: not a .npy file')
        if prefix[6] == 1:
            hlen, offset = struct.unpack('<H', fh.read(2))[0], 10
        else:
            hlen, offset = struct.unpack('<I', fh.read(4))[0], 12
        header = ast.literal_eval(fh.read(hlen).decode('latin1'))
    if header['fortran_order'] or header['descr'] != '|u1':
        raise ValueError(f'{path}: expected a C-order uint8 array')
    return header, offset + hlen


def _save_rows(source, destination, start, stop):
    """Write rows [start, stop) of a uint8 .npy file as a new .npy file."""
    header, offset = _npy_layout(source)
    shape = tuple(header['shape'])
    row = 1
    for dim in shape[1:]:
        row *= dim
    with open(source, 'rb') as fh:
        fh.seek(offset + start * row)
        data = fh.read((stop - start) * row)
    if len(data) != (stop - start) * row:
        raise ValueError(f'{source}: truncated')
    new_shape = (stop - start,) + shape[1:]
    text = "{'descr': '|u1', 'fortran_order': False, 'shape': %r, }" % (new_shape,)
    text += ' ' * (GROWTH_AXIS_MAX_DIGITS - len(repr(new_shape[0])))
    pad = 64 - ((10 + len(text) + 1) % 64)
    text += ' ' * pad + '\n'
    with open(destination, 'wb') as fh:
        fh.write(b'\x93NUMPY\x01\x00' + struct.pack('<H', len(text)) + text.encode('latin1'))
        fh.write(data)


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
    _save_rows(full / 'labels.npy', visible / 'labels.npy', 40000, 45000)
    for corruption in VISIBLE:
        _save_rows(full / f'{corruption}.npy', visible / f'{corruption}.npy', 40000, 45000)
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
