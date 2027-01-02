"""Tests that run without NI-SCOPE: the driver library is replaced by a fake."""
import ctypes
import ctypes.util
import importlib
import sys
import unittest
import unittest.mock

import numpy


class FakeLibrary(object):
    """Every niScope_* function succeeds (returns 0) and records its call."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append(name)
            return 0
        return call


def import_niscope(fake):
    sys.modules.pop('niscope', None)
    loader = 'windll' if hasattr(ctypes, 'windll') else 'cdll'
    with unittest.mock.patch.object(ctypes.util, 'find_library', return_value='niScope_64'), \
            unittest.mock.patch.object(getattr(ctypes, loader), 'LoadLibrary', return_value=fake):
        return importlib.import_module('niscope')


class FakeScope(object):
    def __init__(self, data):
        self.data = data
        self.fetched = []

    def Fetch(self, channelList="0"):
        self.fetched.append(channelList)
        return self.data


class TestAcquisition(unittest.TestCase):
    def setUp(self):
        self.niscope = import_niscope(FakeLibrary())

    def tearDown(self):
        sys.modules.pop('niscope', None)

    def test_iterating_yields_each_waveform_once(self):
        data = numpy.arange(12, dtype=numpy.float64).reshape((3, 4), order='F')
        scope = FakeScope(data)
        waveforms = list(self.niscope.Acquisition(scope, "0,1"))
        self.assertEqual(scope.fetched, ["0,1"])
        self.assertEqual(len(waveforms), 4)
        for record, waveform in enumerate(waveforms):
            numpy.testing.assert_array_equal(waveform, data[:, record])

    def test_iter_returns_an_iterator(self):
        acquisition = self.niscope.Acquisition(FakeScope(numpy.zeros((2, 1))))
        iterator = iter(acquisition)
        self.assertIs(iter(iterator), iterator)
        numpy.testing.assert_array_equal(next(iterator), numpy.zeros(2))
        self.assertRaises(StopIteration, next, iterator)

    def test_initiate_acquisition_returns_acquisition_of_that_scope(self):
        scope = self.niscope.Scope("Dev1")
        acquisition = scope.InitiateAcquisition()
        self.assertIsInstance(acquisition, self.niscope.Acquisition)
        self.assertIs(acquisition.scope, scope)


class TestMissingLibrary(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop('niscope', None)

    def test_import_without_driver_raises_import_error_with_reason(self):
        sys.modules.pop('niscope', None)
        with unittest.mock.patch.object(ctypes.util, 'find_library', return_value=None):
            with self.assertRaises(ImportError) as raised:
                importlib.import_module('niscope')
        self.assertIn('NI-SCOPE', str(raised.exception))


if __name__ == '__main__':
    unittest.main()
