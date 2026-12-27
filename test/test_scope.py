"""Scope methods against a recording stand-in for the NI-SCOPE C library.

The fake answers every niScope_* call with status 0 (or a chosen error),
records the arguments, and writes the outputs the real driver writes:
waveform counts, record length, attribute values, error text and samples.
"""
import ctypes
import ctypes.util
import importlib
import sys
from unittest import mock

import numpy
import pytest


class FakeDriver:
    def __init__(self):
        self.calls = []
        self.status = {}
        self.num_wfms = 1
        self.record_length = 4
        self.attributes = {}
        self.samples = None

    def __getattr__(self, name):
        if not name.startswith('niScope_'):
            raise AttributeError(name)

        def call(*args):
            self.calls.append((name[len('niScope_'):], args))
            handler = getattr(self, 'on_' + name[len('niScope_'):], None)
            if handler:
                handler(*args)
            return self.status.get(name[len('niScope_'):], 0)
        return call

    def last(self, function):
        return [args for name, args in self.calls if name == function][-1]

    def on_ActualNumWfms(self, _vi, _channels, num_wfms):
        num_wfms._obj.value = self.num_wfms

    def on_ActualRecordLength(self, _vi, record):
        record._obj.value = self.record_length

    def on_AcquisitionStatus(self, _vi, status):
        status._obj.value = 1

    def _get_attribute(self, _vi, _channels, attribute, var):
        var._obj.value = self.attributes[attribute.value]

    on_GetAttributeViInt32 = _get_attribute
    on_GetAttributeViReal64 = _get_attribute
    on_GetAttributeViBoolean = _get_attribute

    def on_errorHandler(self, _vi, code, _source, description):
        description.value = b'error %d' % code.value

    def _fetch(self, _vi, _channels, _timeout, _samples, buffer_address, info):
        if self.samples is not None:
            ctypes.memmove(buffer_address, self.samples.ctypes.data, self.samples.nbytes)
        info._obj[0].actualSamples = len(self.samples) if self.samples is not None else 0
        info._obj[0].xIncrement = 1e-6

    on_Fetch = _fetch
    on_FetchBinary16 = _fetch


@pytest.fixture
def driver():
    fake = FakeDriver()
    sys.modules.pop('niscope', None)
    loader = 'windll' if hasattr(ctypes, 'windll') else 'cdll'
    with mock.patch.object(ctypes.util, 'find_library', return_value='niScope_64'), \
            mock.patch.object(getattr(ctypes, loader), 'LoadLibrary', return_value=fake):
        fake.module = importlib.import_module('niscope')
    yield fake
    sys.modules.pop('niscope', None)


@pytest.fixture
def scope(driver):
    return driver.module.Scope('Dev2')


def _values(args):
    return [getattr(arg, 'value', arg) for arg in args[1:]]


def test_init_opens_the_named_resource(driver, scope):
    resource, id_query, reset, session = driver.last('init')
    assert resource.value == b'Dev2'
    assert (id_query.value, reset.value) == (0, 0)
    assert session._obj is scope


def test_bytes_resource_names_are_passed_as_is(driver):
    driver.module.Scope(b'PXI1Slot2', IDQuery=True, resetDevice=True)
    resource, id_query, reset, _session = driver.last('init')
    assert resource.value == b'PXI1Slot2'
    assert (id_query.value, reset.value) == (1, 1)


def test_string_arguments_are_encoded(driver, scope, capsys):
    scope.CALL('Commit', 'text')
    assert driver.last('Commit') == (b'text',)
    assert 'is unicode' in capsys.readouterr().out


def test_failed_call_raises_with_the_driver_message(driver, scope):
    driver.status['Abort'] = -1074118634
    with pytest.raises(Exception, match='error -1074118634'):
        scope.Abort()


def test_simple_calls_pass_the_session(driver, scope):
    for method in ('AutoSetup', 'Abort', 'Commit', 'close'):
        getattr(scope, method)()
        assert driver.last(method)[0] is scope


def test_configure_acquisition_and_horizontal_timing(driver, scope):
    module = driver.module
    scope.ConfigureAcquisition(module.VAL.FLEXRES)
    assert _values(driver.last('ConfigureAcquisition')) == [module.VAL.FLEXRES]
    scope.ConfigureHorizontalTiming(sampleRate=1e6, numPts=500, refPosition=0.25, numRecords=3,
                                    enforceRealtime=False)
    assert _values(driver.last('ConfigureHorizontalTiming')) == [1e6, 500, 0.25, 3, 0]
    assert scope.RecordLength == 500


def test_configure_vertical_and_channel_characteristics(driver, scope):
    module = driver.module
    scope.ConfigureVertical(channelList='1', voltageRange=2, offset=0.5, coupling=module.COUPLING.AC,
                            probeAttenuation=10, enabled=False)
    assert _values(driver.last('ConfigureVertical')) == [b'1', 2.0, 0.5, module.COUPLING.AC, 10.0, 0]
    scope.ConfigureChanCharacteristics('0', 50.0, 20e6)
    assert _values(driver.last('ConfigureChanCharacteristics')) == [b'0', 50.0, 20e6]


@pytest.mark.parametrize(
    ('trigger_type', 'settings', 'expected'),
    [
        ('Immediate', {}, []),
        ('Edge', {}, [b'VAL_EXTERNAL', 0.0, 1, 1, 0.0, 0.0]),
        ('Edge', {'triggerSource': '0', 'level': 0.2, 'slope': 0}, [b'0', 0.2, 0, 1, 0.0, 0.0]),
        ('Hysteresis', {'hysteresis': 0.1}, [b'0', 0.0, 0.1, 1, 1, 0.0, 0.0]),
        ('Window', {'highLevel': 0.5, 'windowMode': 1}, [b'0', 0.0, 0.5, 1, 1, 0.0, 0.0]),
        ('Software', {'holdoff': 1e-3, 'delay': 2e-3}, [1e-3, 2e-3]),
        ('Digital', {'slope': 0}, [b'0', 0, 0.0, 0.0]),
        ('Video', {'enableDCRestore': True, 'lineNumber': 21}, [b'0', 1, 2, 1, 21, 1, 1, 0.0, 0.0]),
    ],
)
def test_configure_trigger(driver, scope, trigger_type, settings, expected):
    scope.ConfigureTrigger(trigger_type, **settings)
    assert _values(driver.last('ConfigureTrigger' + trigger_type)) == expected


def test_unknown_trigger_type_is_rejected(scope):
    with pytest.raises(KeyError):
        scope.ConfigureTrigger('Telepathic')


def test_export_signal(driver, scope):
    module = driver.module
    scope.ExportSignal()
    assert _values(driver.last('ExportSignal')) == [module.NISCOPE_VAL_REF_TRIGGER, b'',
                                                    module.NISCOPE_VAL_RTSI_0.encode()]
    scope.ExportSignal(signal=4, outputTerminal='VAL_PFI_1', signalIdentifier='x')
    assert _values(driver.last('ExportSignal')) == [4, b'x', b'VAL_PFI_1']


def test_status_and_sizes_come_from_the_driver(driver, scope):
    driver.num_wfms = 6
    driver.record_length = 2048
    assert scope.AcquisitionStatus() == 1
    assert scope.ActualNumWfms('0,1') == 6
    assert driver.last('ActualNumWfms')[1].value == b'0,1'
    assert scope.ActualRecordLength == 2048


def test_get_attribute_by_visa_or_python_type(driver, scope):
    module = driver.module
    driver.attributes[module.NISCOPE_ATTR_HORZ_SAMPLE_RATE] = 2.5e6
    driver.attributes[module.NISCOPE_ATTR_HORZ_NUM_RECORDS] = 4
    driver.attributes[module.NISCOPE_ATTR_FETCH_RECORD_NUMBER] = 2
    driver.attributes[module.NISCOPE_ATTR_FETCH_NUM_RECORDS] = 3
    driver.attributes[module.NISCOPE_ATTR_ALLOW_MORE_RECORDS_THAN_MEMORY] = 1
    assert scope.ActualSamplingRate == 2.5e6
    assert scope.NumRecords == 4
    assert scope.FetchRecordNumber == 2
    assert scope.FetchNumberRecords == 3
    assert scope.AllowMoreRecordsThanMemory == 1
    assert driver.last('GetAttributeViBoolean')[2].value == module.NISCOPE_ATTR_ALLOW_MORE_RECORDS_THAN_MEMORY
    assert scope.GetAttribute(module.NISCOPE_ATTR_HORZ_NUM_RECORDS, module.ViInt32, '0') == 4
    assert driver.last('GetAttributeViInt32')[1].value == b'0'


def test_set_attribute_picks_the_visa_type_from_the_value(driver, scope):
    module = driver.module
    scope.FetchRecordNumber = 5
    assert _values(driver.last('SetAttributeViInt32')) == [b'', module.NISCOPE_ATTR_FETCH_RECORD_NUMBER, 5]
    scope.FetchNumberRecords = 2.0
    assert _values(driver.last('SetAttributeViInt32')) == [b'', module.NISCOPE_ATTR_FETCH_NUM_RECORDS, 2]
    scope.AllowMoreRecordsThanMemory = 1
    assert _values(driver.last('SetAttributeViBoolean')) == [
        b'', module.NISCOPE_ATTR_ALLOW_MORE_RECORDS_THAN_MEMORY, 1]
    scope.NumRecords = 7
    assert _values(driver.last('SetAttributeViInt32'))[-1] == 7
    scope.SetAttribute(module.NISCOPE_ATTR_HORZ_SAMPLE_RATE, 1e6, '1')
    assert _values(driver.last('SetAttributeViReal64')) == [b'1', module.NISCOPE_ATTR_HORZ_SAMPLE_RATE, 1e6]


def test_check_attribute(driver, scope):
    module = driver.module
    scope.CheckAttribute('0', module.NISCOPE_ATTR_HORZ_NUM_RECORDS, 3)
    assert _values(driver.last('CheckAttributeViInt32')) == [b'0', module.NISCOPE_ATTR_HORZ_NUM_RECORDS, 3]
    scope.CheckAttribute('0', module.NISCOPE_ATTR_HORZ_SAMPLE_RATE, 1.5)
    assert _values(driver.last('CheckAttributeViReal64'))[-1] == 1.5


def test_fetch_allocates_a_record_per_waveform(driver, scope):
    scope.ConfigureHorizontalTiming(numPts=4)
    driver.num_wfms = 2
    driver.samples = numpy.arange(8, dtype=numpy.float64)
    data = scope.Fetch('0', timeout=2)
    assert data.shape == (4, 2)
    assert data.flags['F_CONTIGUOUS']
    numpy.testing.assert_array_equal(data[:, 0], [0, 1, 2, 3])
    numpy.testing.assert_array_equal(data[:, 1], [4, 5, 6, 7])
    _vi, _channels, timeout, samples, _buffer, _info = driver.last('Fetch')
    assert (timeout.value, samples.value) == (2.0, 4)
    assert len(scope.info) == 2
    assert scope.info[0].actualSamples.value == 8
    assert scope.info[0].xIncrement.value == 1e-6


def test_fetch_into_a_given_integer_buffer(driver, scope):
    scope.ConfigureHorizontalTiming(numPts=3)
    driver.samples = numpy.array([-1, 0, 1], dtype=numpy.int16)
    buf = numpy.zeros((3, 1), dtype=numpy.int16, order='F')
    assert scope.Fetch('0', buf) is buf
    numpy.testing.assert_array_equal(buf[:, 0], [-1, 0, 1])


def test_fetch_checks_a_given_buffer_against_the_acquisition(driver, scope):
    scope.ConfigureHorizontalTiming(numPts=3)
    driver.num_wfms = 2
    with pytest.raises(AssertionError):
        scope.Fetch('0', numpy.zeros((3, 1), order='F'))
    with pytest.raises(AssertionError):
        scope.Fetch('0', numpy.zeros((5, 2), order='F'))


def test_fetch_rejects_unsupported_sample_types(driver, scope):
    scope.ConfigureHorizontalTiming(numPts=2)
    with pytest.raises(KeyError):
        scope.Fetch('0', numpy.zeros((2, 1), dtype=numpy.float32, order='F'))


def test_read_runs_a_whole_acquisition_and_closes(driver, scope):
    driver.samples = numpy.ones(1000)
    data = scope.read()
    assert data.shape == (1000, 1)
    names = [name for name, _args in driver.calls]
    assert names[-7:] == ['ConfigureHorizontalTiming', 'ConfigureVertical', 'ConfigureTriggerImmediate',
                          'InitiateAcquisition', 'ActualNumWfms', 'Fetch', 'close']


def test_error_message_is_a_stub(scope):
    assert scope.error_message(1) is None


def test_missing_driver_on_windows_names_the_dll(monkeypatch):
    sys.modules.pop('niscope', None)
    monkeypatch.setattr('os.name', 'nt')
    with mock.patch.object(ctypes.util, 'find_library', return_value=None):
        with pytest.raises(ImportError, match='niscope.dll'):
            importlib.import_module('niscope')
    sys.modules.pop('niscope', None)
