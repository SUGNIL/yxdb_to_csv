#!/usr/bin/env python3
"""
yxdb_to_csv_optimized.py

Optimized YXDB -> CSV converter (same implementation as `yxdb_to_csv_fast.py`).

This file is a copy of the fast converter saved under a stable, explicit name
so you can keep the original `yxdb_to_csv.py` untouched and still use the
optimized converter.
"""
from __future__ import annotations

import argparse
import csv
import base64
import os
from datetime import datetime
from typing import Optional, Callable, List
import multiprocessing as mp

from yxdb.yxdb_reader import YxdbReader
from yxdb import spatial


def _timestamped_path(path: str) -> str:
    base, ext = os.path.splitext(path)
    if not ext:
        ext = '.csv'
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"{base}_{ts}{ext}"


def _make_spatial_formatter(mode: str) -> Callable[[Optional[bytes]], str]:
    if mode == 'geojson':
        def f(v):
            return '' if v is None else spatial.to_geojson(v)
    elif mode == 'bytes':
        def f(v):
            return '' if v is None else v.decode('latin1') if isinstance(v, (bytes, bytearray)) else str(v)
    elif mode == 'skip':
        def f(v):
            return ''
    else:
        def f(v):
            return '' if v is None else spatial.to_geojson(v)
    return f


def _make_blob_formatter(mode: str) -> Callable[[Optional[bytes]], str]:
    if mode == 'base64':
        def f(v):
            return '' if v is None else base64.b64encode(v).decode('ascii')
    elif mode == 'hex':
        def f(v):
            return '' if v is None else v.hex()
    elif mode == 'bytes':
        def f(v):
            return '' if v is None else v.decode('latin1') if isinstance(v, (bytes, bytearray)) else str(v)
    elif mode == 'skip':
        def f(v):
            return ''
    else:
        def f(v):
            return '' if v is None else base64.b64encode(v).decode('ascii')
    return f


def _make_date_formatter() -> Callable[[Optional[object]], str]:
    def f(v):
        return '' if v is None else v.isoformat(sep=' ')
    return f


def _make_generic_formatter() -> Callable[[Optional[object]], str]:
    def f(v):
        return '' if v is None else str(v)
    return f


def _build_formatters(meta_fields, spatial_mode: str, blob_mode: str) -> List[Callable[[Optional[object]], str]]:
    fmts: List[Callable[[Optional[object]], str]] = []
    spatial_fmt = _make_spatial_formatter(spatial_mode)
    blob_fmt = _make_blob_formatter(blob_mode)
    date_fmt = _make_date_formatter()
    generic_fmt = _make_generic_formatter()

    for m in meta_fields:
        dt = getattr(m, 'data_type', '')
        if dt == 'SpatialObj':
            fmts.append(spatial_fmt)
        elif dt == 'Blob':
            fmts.append(blob_fmt)
        elif dt in ('Date', 'DateTime'):
            fmts.append(date_fmt)
        else:
            fmts.append(generic_fmt)

    return fmts


def convert_yxdb_to_csv_fast(
    input_path: str,
    output_path: Optional[str] = None,
    delimiter: str = ',',
    spatial_mode: str = 'geojson',
    blob_mode: str = 'base64',
    batch_size: int = 10000,
    add_timestamp: bool = False,
    use_pandas: bool = False,
) -> str:
    """Convert `input_path` to CSV using precompiled formatters and batched writes.

    Returns the final output path.
    """
    if output_path is None:
        base, _ = os.path.splitext(input_path)
        output_path = base + '.csv'

    if add_timestamp:
        output_path = _timestamped_path(output_path)

    reader = YxdbReader(path=input_path)
    try:
        fields = reader.list_fields()
        meta = reader._fields

        header = [f.name for f in fields]
        formatters = _build_formatters(meta, spatial_mode, blob_mode)
        num_fields = len(formatters)

        # If requested, use pandas to write batches via DataFrame.to_csv()
        if use_pandas:
            try:
                import pandas as pd
            except Exception as e:
                raise RuntimeError('pandas is required for use_pandas=True') from e

            next_record = reader.next
            read_index = reader.read_index
            fmts = formatters

            first_write = True
            batch = []
            append = batch.append

            while next_record():
                row = [fmts[i](read_index(i)) for i in range(num_fields)]
                append(row)

                if len(batch) >= batch_size:
                    df = pd.DataFrame(batch, columns=header)
                    mode = 'w' if first_write else 'a'
                    header_flag = first_write
                    df.to_csv(output_path, mode=mode, header=header_flag, index=False, sep=delimiter, encoding='utf-8')
                    first_write = False
                    batch.clear()

            if batch:
                df = pd.DataFrame(batch, columns=header)
                mode = 'w' if first_write else 'a'
                header_flag = first_write
                df.to_csv(output_path, mode=mode, header=header_flag, index=False, sep=delimiter, encoding='utf-8')

        elif use_proc:
            # Producer/consumer: producer formats rows and sends batches to writer process
            queue_max = max(1, queue_size)
            q: mp.Queue = mp.SimpleQueue() if queue_max <= 0 else mp.Queue(maxsize=queue_max)

            def _writer_proc(q: mp.Queue, out_path: str, delim: str, hdr: List[str]):
                # runs in separate process: consumes batches and writes to disk
                with open(out_path, 'w', buffering=(1 << 20), newline='', encoding='utf-8') as csvfile:
                    writer = csv.writer(csvfile, delimiter=delim)
                    writer.writerow(hdr)
                    while True:
                        batch = q.get()
                        if batch is None:
                            break
                        writer.writerows(batch)

            writer_proc = mp.Process(target=_writer_proc, args=(q, output_path, delimiter, header), daemon=False)
            writer_proc.start()

            next_record = reader.next
            read_index = reader.read_index
            fmts = formatters

            batch = []
            while next_record():
                row = [fmts[i](read_index(i)) for i in range(num_fields)]
                batch.append(row)
                if len(batch) >= batch_size:
                    q.put(batch)
                    batch = []

            if batch:
                q.put(batch)

            # send sentinel and wait
            q.put(None)
            writer_proc.join()

        else:
            # Use a large buffer to reduce syscalls
            with open(output_path, 'w', buffering=(1 << 20), newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile, delimiter=delimiter)
                writer.writerow(header)

                # Localize for speed
                next_record = reader.next
                read_index = reader.read_index
                fmts = formatters
                w_writerows = writer.writerows

                batch = []
                append = batch.append

                while next_record():
                    # Use index-based loop to avoid enumerate overhead
                    row = [fmts[i](read_index(i)) for i in range(num_fields)]
                    append(row)

                    if len(batch) >= batch_size:
                        w_writerows(batch)
                        batch.clear()

                if batch:
                    w_writerows(batch)

    finally:
        try:
            reader.close()
        except Exception:
            pass

    return output_path


def _parse_args():
    p = argparse.ArgumentParser(description='High-performance conversion: .yxdb -> .csv')
    p.add_argument('input', help='Path to input .yxdb file')
    p.add_argument('-o', '--output', help='Output CSV file path')
    p.add_argument('-d', '--delimiter', default=',', help='CSV delimiter (default: ,)')
    p.add_argument('--spatial', choices=['geojson', 'bytes', 'skip'], default='geojson', help="How to handle SpatialObj fields")
    p.add_argument('--blob', choices=['base64', 'hex', 'bytes', 'skip'], default='base64', help='How to handle Blob fields')
    p.add_argument('--batch-size', type=int, default=10000, help='Number of rows per write batch (default: 10000)')
    p.add_argument('--timestamp', action='store_true', help='Append timestamp to output filename')
    p.add_argument('--pandas', action='store_true', help='Use pandas DataFrame.to_csv() for faster batch writes (requires pandas)')
    return p.parse_args()


def main():
    args = _parse_args()
    out = convert_yxdb_to_csv_fast(
        args.input,
        args.output,
        args.delimiter,
        args.spatial,
        args.blob,
        args.batch_size,
        args.timestamp,
        args.pandas,
    )
    print(f'Written CSV to: {out}')


if __name__ == '__main__':
    main()
