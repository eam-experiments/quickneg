# Copyright [2024] Luis Alberto Pineda Cortés & Rafael Morales Gamboa.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import constants


class QuDeq:
    """Quantizer/dequantizer class.

    Provides the methods for quantizing and dequantizing data on the basis
    of an original corpus and a given number of discrete values. Quantization
    and dequantization is done using minima and maxima data per column.
    """

    def __init__(self, corpus: np.ndarray, percentiles=False):
        self.minima, self.maxima = self.get_min_max(corpus, percentiles)
        idx = np.where(self.minima == self.maxima)[0]
        if len(idx) > 0:
            print(
                f'Minima and maxima have the same value in position(s): {idx.tolist()}'
            )

    @classmethod
    def from_stream(cls, chunk_iterator, percentiles=False):
        """Initialize by streaming chunks rather than loading all data at once.

        Percentile mode is not supported for streaming because per-chunk
        percentiles do not compose into global percentiles.  Use the regular
        constructor (which requires the full corpus) when percentiles=True.
        """
        if percentiles:
            raise ValueError(
                'Percentile mode requires the full corpus; '
                'use QuDeq(corpus, percentiles=True) instead.'
            )
        minima = None
        maxima = None
        for chunk in chunk_iterator:
            c_min = np.min(chunk, axis=0)
            c_max = np.max(chunk, axis=0)
            if minima is None:
                minima = c_min.copy()
                maxima = c_max.copy()
            else:
                np.minimum(minima, c_min, out=minima)
                np.maximum(maxima, c_max, out=maxima)
        obj = cls.__new__(cls)
        obj.minima = minima
        obj.maxima = maxima
        idx = np.where(minima == maxima)[0]
        if len(idx) > 0:
            print(
                f'Minima and maxima have the same value in position(s): {idx.tolist()}'
            )
        return obj

    def get_min_max(self, a: np.ndarray, percentiles: bool):
        """Produces desirable minimum and maximum values for features."""
        if percentiles:
            return np.percentile(
                a, constants.minimum_percentile, axis=0
            ), np.percentile(a, constants.maximum_percentile, axis=0)
        else:
            return np.min(a, axis=0), np.max(a, axis=0)

    def quantize(self, a: np.ndarray, m: int):
        if a.ndim > 2:
            raise ValueError(f'The array as more than two dimensions: {a.shape}.')
        same = self.minima == self.maxima
        with np.errstate(divide='ignore', invalid='ignore'):
            scaled = (m - 1) * (a - self.minima) / (self.maxima - self.minima)
        b = np.round(scaled)
        b = np.where(np.isnan(a) & ~same, self.maxima + 1, b)
        b = np.where(same, np.round((m - 1) / 2), b)
        return b.astype(int)

    def dequantize(self, a: np.array, m: int):
        if a.ndim > 2:
            raise ValueError(f'The array as more than two dimensions: {a.shape}.')
        if m == 1:
            b = np.broadcast_to((self.maxima - self.minima) / 2, a.shape)
        else:
            b = (self.maxima - self.minima) * a / (m - 1) + self.minima
        return b.astype(float)
