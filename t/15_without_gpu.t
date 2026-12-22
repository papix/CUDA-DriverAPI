use v5.40;
use Test2::V0;

use Carp ();
use CUDA::DriverAPI;
use CUDA::DriverAPI::Device;
use CUDA::DriverAPI::Error;
use CUDA::DriverAPI::Memory;

# Nothing here needs a device: it runs on machines with only the toolkit.

subtest 'f32 rounds to nearest like a C cast' => sub {
    my $max      = 3.4028234663852886e38;    # FLT_MAX
    my $midpoint = 2**128 - 2**103;    # FLT_MAX + half an ulp: ties to even, which is infinity
    my $below    = $midpoint - 2**75;    # the double before it
    my $f32      = sub ($v) { unpack 'f', CUDA::DriverAPI::_pack_f32($v) };

    is $f32->($max),         $max,     'FLT_MAX';
    is $f32->(3.4028235e38), $max,     '3.4028235e38 is FLT_MAX';
    is $f32->($below),       $max,     'just below the midpoint';
    is $f32->(-$below),      -$max,    'negative';
    is $f32->($midpoint),    9**9**9,  'the midpoint';
    is $f32->(-$midpoint),   -9**9**9, 'negative midpoint';
    is $f32->( 1e39),        9**9**9,  'far beyond';
    is $f32->(-1e39),        -9**9**9, 'far beyond, negative';

    # write_array shares the conversion; write into a Perl string as host memory.
    my $buffer = "\0" x 16;
    my $ptr    = unpack 'J', pack 'P', $buffer;
    CUDA::DriverAPI::_write_array(undef, $ptr, 16, [ $below, -$below, $midpoint, 1e39 ], 'f32', 1, 0, 1);
    is [ unpack 'f4', $buffer ], [ $max, -$max, 9**9**9, 9**9**9 ], 'write_array';
};

subtest 'compile croaks when nothing but LTO IR is produced' => sub {
    my $e = dies {
        CUDA::DriverAPI::_compile('extern "C" __global__ void k() {}',
            'k.cu', [ '--gpu-architecture=compute_75', '-dlto' ], []);
    };
    isa_ok $e, ['CUDA::DriverAPI::Error'];
    is $e->kind, 'NVRTC';
    like "$e", qr/neither a cubin nor PTX/;

    my @ok =
        CUDA::DriverAPI::_compile('extern "C" __global__ void k() {}', 'k.cu', ['--gpu-architecture=compute_75'], []);
    like $ok[0], qr/\.version/, 'ordinary PTX still works';
};

subtest 'argument errors keep the caller line when a path has a space' => sub {
    my $croaks = eval <<'PERL' or die $@;
#line 1 "/opt/with space/lib/Module.pm"
sub { Carp::croak("bad value at index 3") };
PERL
    my $line = __LINE__ + 1;
    my $e    = dies { CUDA::DriverAPI::Memory::_at_caller($croaks) };
    is $e, "bad value at index 3 at " . __FILE__ . " line $line.\n", 'no internal location left';

    # Plain die at a path with spaces, as XS croak reports it.
    my $dies = eval <<'PERL' or die $@;
#line 7 "/opt/with space/lib/Module.pm"
sub { die "Array of 8 bytes exceeds the buffer" . sprintf(" at %s line %d.\n", "/opt/with space/x.pm", 12) };
PERL
    $line = __LINE__ + 1;
    $e    = dies { CUDA::DriverAPI::Memory::_at_caller($dies) };
    is $e, "Array of 8 bytes exceeds the buffer at " . __FILE__ . " line $line.\n";
};

subtest 'a resource freed despite a failed wait is not freed again' => sub {
    my $device = bless {
        ordinal     => 0,
        context     => 'ctx',
        pid         => $$,
        allocations => {},
        libraries   => {},
        resources   => {},
        owners      => {},
        },
        'CUDA::DriverAPI::Device';

    my $freed = 0;
    my $fail  = sub ($call) {
        return sub (@) {
            $freed++;
            CUDA::DriverAPI::Error::_throw('CUDA', $call, 999, 'CUDA_ERROR_UNKNOWN', undef, undef);
        };
    };

    # _host_free frees, then reports the failed synchronization.
    my $token = $device->_own_resource('host:1', $fail->('CtxSynchronize'), 1);
    like dies { $device->_release_resource('host:1', $token) }, qr/CtxSynchronize/;
    ok !exists $device->{resources}{'host:1'}, 'no record is left';
    is $freed, 1;

    # A failed free leaves the record, so that destroy retries it.
    $token = $device->_own_resource('host:2', $fail->('MemFreeHost'), 2);
    like dies { $device->_release_resource('host:2', $token) }, qr/MemFreeHost/;
    ok exists $device->{resources}{'host:2'}, 'record kept after a failed free';
    is $freed, 2;

    $device->{context} = undef;    # nothing for the fake device's DESTROY to release
};

done_testing;
