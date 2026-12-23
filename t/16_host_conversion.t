use v5.40;
use Test2::V0;

use FindBin;
use lib "$FindBin::Bin/lib";
use DriverAPITest qw(no_device_reason);
use CUDA::DriverAPI;
use CUDA::DriverAPI::Device;
use CUDA::DriverAPI::Error;
use CUDA::DriverAPI::Kernel;
use CUDA::DriverAPI::Memory;

# Host-side conversion and argument checks. Nothing here needs a device, so it
# never skips: arrays are written into a Perl string used as host memory
# (`_write_array(..., host => 1)`), as t/15_without_gpu.t does.

my %FORMAT = (
    i8  => 'c',
    u8  => 'C',
    i16 => 's',
    u16 => 'S',
    i32 => 'l',
    u32 => 'L',
    i64 => 'q',
    u64 => 'Q',
    f32 => 'f',
    f64 => 'd',
);

# The integer types with the bounds as exact decimal strings.
my %BOUNDS = (
    i8  => [ '-128',                 '127' ],
    u8  => [ '0',                    '255' ],
    i16 => [ '-32768',               '32767' ],
    u16 => [ '0',                    '65535' ],
    i32 => [ '-2147483648',          '2147483647' ],
    u32 => [ '0',                    '4294967295' ],
    i64 => [ '-9223372036854775808', '9223372036854775807' ],
    u64 => [ '0',                    '18446744073709551615' ],
);
my @INT_TYPES = qw(i8 u8 i16 u16 i32 u32 i64 u64);

# Writes @$array as $type into a scratch string and returns the stored bytes,
# or the error message (as a plain string).
sub write_bytes ($array, $type, $rank = 1, $size = 256) {
    my $scratch = "\0" x $size;
    my $ptr     = unpack 'J', pack 'P', $scratch;
    my $ok      = eval { CUDA::DriverAPI::_write_array(undef, $ptr, $size, $array, $type, $rank, 0, 1); 1 };
    return (undef,    $@) unless $ok;
    return ($scratch, undef);
}

subtest '_check_range' => sub {
    my $buffer = bless { size => 100 }, 'CUDA::DriverAPI::Memory';
    my $check  = sub { CUDA::DriverAPI::Memory::_check_range($buffer, @_) };
    is dies   { $check->(0,   100) }, undef, 'whole buffer';
    is dies   { $check->(100, 0) },   undef, 'empty range at the end';
    is dies   { $check->(99,  1) },   undef, 'last byte';
    like dies { $check->(100, 1) }, qr/\ARange 100\.\.101 is outside the buffer of 100 bytes at /, 'one past the end';
    like dies { $check->(101, 0) }, qr/\ARange 101\.\.101 is outside the buffer of 100 bytes at /,
        'offset past the end';
    for my $big ('9007199254740993', '9223372036854775808', '18446744073709551615', '18446744073709551616') {
        like dies { $check->($big, 0) },    qr/outside the buffer of 100 bytes|Invalid offset/, "offset $big";
        like dies { $check->(0,    $big) }, qr/outside the buffer of 100 bytes|Invalid offset/, "size $big";
        like dies { $check->($big, $big) }, qr/outside the buffer of 100 bytes|Invalid offset/, "offset and size $big";
    }

    # Near 2**64 the sum of offset and size must not wrap into the buffer.
    like dies { $check->('18446744073709551615', 1) }, qr/outside the buffer of 100 bytes/,
        'offset + size beyond 2**64';
    like dies { $check->('9223372036854775808', '9223372036854775808') }, qr/outside the buffer of 100 bytes/,
        'two halves of 2**64';

    # A wrapped buffer may be as large as 2**64 - 1 bytes, where floating
    # point sums lose the last byte.
    my $huge       = bless { size => '18446744073709551615' }, 'CUDA::DriverAPI::Memory';
    my $huge_check = sub { CUDA::DriverAPI::Memory::_check_range($huge, @_) };
    is dies { $huge_check->('18446744073709551614', 1) }, undef, 'the last byte of a 2**64 - 1 byte buffer';
    like dies { $huge_check->('18446744073709551615', 1) }, qr/outside the buffer of 18446744073709551615 bytes/,
        'one past the end of a 2**64 - 1 byte buffer';
    like dies { $huge_check->('9007199254740993', '18446744073709551000') }, qr/outside the buffer/,
        'a sum beyond 2**64 - 1';
    is dies { $huge_check->('9007199254740993', '9007199254740993') }, undef, 'odd sums beyond 2**53';
    for my $bad ('-1', '1.5', 'abc', '', '1e3', ' 1', "1\n", '+1') {
        like dies { $check->($bad, 0) }, qr/\AInvalid offset or size: \Q$bad\E at /, "offset '$bad'";
    }
};

subtest 'GPU tests skip only when there is no driver or device' => sub {
    my $throw = sub ($name) {
        return sub { CUDA::DriverAPI::Error::_throw('CUDA', 'Init', 1, $name, undef, undef) };
    };
    is no_device_reason(sub { 1 }), undef, 'a working device does not skip';
    for my $name (qw(CUDA_ERROR_NO_DEVICE CUDA_ERROR_NOT_INITIALIZED)) {
        like no_device_reason($throw->($name)), qr/\ACUDA device is not available: CUDA error at Init: \Q$name\E/,
            "$name skips";
    }
    like no_device_reason(sub { die "CUDA driver not found: libcuda.so.1: cannot open shared object file\n" }),
        qr/\ACUDA device is not available: CUDA driver not found: libcuda/, 'a missing libcuda skips';
    for my $name (qw(CUDA_ERROR_OUT_OF_MEMORY CUDA_ERROR_INVALID_DEVICE CUDA_ERROR_UNKNOWN)) {
        my $e = dies { no_device_reason($throw->($name)) };
        isa_ok $e, ['CUDA::DriverAPI::Error'], "$name is not a reason to skip";
        is $e->name, $name, "the error is passed on ($name)";
    }
    like dies {
        no_device_reason(sub { die "CUDA driver too old: version 11000\n" })
    }, qr/\ACUDA driver too old/, 'an old driver fails';
    like dies {
        no_device_reason(sub { die "something else\n" })
    }, qr/\Asomething else/, 'any other error fails';
};

subtest 'NUL bytes are refused before they truncate a C string' => sub {
    my $arch = ['--gpu-architecture=compute_75'];
    my $src  = 'extern "C" __global__ void k() {}';
    like dies { CUDA::DriverAPI::_compile("$src\0garbage", 'k.cu', $arch, []) },
        qr/\AThe source cannot contain a NUL byte at /, 'source';
    like dies { CUDA::DriverAPI::_compile($src, "k\0.cu", $arch, []) }, qr/\AThe name cannot contain a NUL byte at /,
        'name';
    like dies { CUDA::DriverAPI::_compile($src, 'k.cu', [ @$arch, "--std=c++17\0x" ], []) },
        qr/\AAn option cannot contain a NUL byte at /, 'option';
    like dies { CUDA::DriverAPI::_compile($src, 'k.cu', $arch, ["k\0"]) },
        qr/\AA name expression cannot contain a NUL byte at /, 'name expression';
    my ($ptx) = CUDA::DriverAPI::_compile($src, 'k.cu', $arch, []);
    like $ptx, qr/\.entry k/, 'without NUL it compiles';

    # A PTX image with a NUL would be cut there; a binary image keeps its NULs.
    like dies { CUDA::DriverAPI::_load_library_data(undef, ".version 8.0\0.target sm_75\n") },
        qr/\AThe image is PTX text with a NUL byte at offset 12 at /, 'PTX text with a NUL';
    like dies { CUDA::DriverAPI::_load_library_data(undef, ".version 8.0\n\0") },
        qr/\A(?!The image is PTX text)/, 'a NUL as the last byte is only the terminator';
    like dies { CUDA::DriverAPI::_load_library_data(undef, ".version 8.0\0\n\0") },
        qr/\AThe image is PTX text with a NUL byte at offset 12 at /, 'a NUL before the last byte';
};

done_testing;
