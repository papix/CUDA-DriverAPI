use v5.40;
use Test2::V0;

use File::Temp ();
use POSIX      ();
use CUDA::DriverAPI;

skip_all "CUDA device is not available: $@" unless eval { CUDA::DriverAPI->device };

my $dev = CUDA::DriverAPI->device;

my $program = $dev->compile(<<'CUDA');
extern "C" __global__ void scale(float *data, int n, double factor)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] *= (float)factor;
}
CUDA
my $scale = $program->kernel('scale');

subtest 'matching kernel arguments run' => sub {
    my $buffer = $dev->buffer(size => 8);
    $buffer->write_array([ 1, 2 ], type => 'f32');

    $scale->launch(grid => 1, block => 32, args => [ $buffer, [ i32 => 2 ], [ f64 => 3 ] ]);
    is $buffer->read_array(type => 'f32', dims => [2]), [ 3, 6 ];
};

subtest 'kernel arguments are checked against the kernel' => sub {

    # cuFuncGetParamInfo needs a CUDA 12.4 driver; older ones launch unchecked.
    skip_all 'the driver cannot report kernel parameters' unless $scale->{sizes};

    my $buffer = $dev->buffer(size => 8);
    $buffer->write_array([ 1, 2 ], type => 'f32');
    my @config = (grid => 1, block => 32);

    like dies { $scale->launch(@config, args => [ $buffer, [ i32 => 2 ] ]) }, qr/Kernel scale takes 3 arguments, got 2/;
    like dies { $scale->launch(@config, args => [ $buffer, [ i32 => 2 ], [ f32 => 3 ] ]) },
        qr/Argument 2 of scale is 4 bytes, the kernel parameter is 8 bytes/;
    like dies { $scale->launch(@config, args => [ $buffer, [ i64 => 2 ], [ f64 => 3 ] ]) },
        qr/Argument 1 of scale is 8 bytes, the kernel parameter is 4 bytes/, 'longer arguments are refused too';
    like dies { $scale->launch(@config, args => [ $buffer, [ i32 => 2 ], [ f64 => 3 ], [ i32 => 0 ] ]) },
        qr/Kernel scale takes 3 arguments, got 4/, 'and extra ones';
    is $buffer->read_array(type => 'f32', dims => [2]), [ 1, 2 ], 'nothing ran';
};

subtest 'without parameter sizes, short arguments still launch' => sub {
    my $unchecked = $program->kernel('scale');
    $unchecked->{sizes} = undef;    # as with a driver before CUDA 12.4
    my $buffer = $dev->buffer(size => 8);
    $buffer->write_array([ 1, 2 ], type => 'f32');
    my @lengths;
    {
        no warnings 'redefine';
        my $launch = \&CUDA::DriverAPI::_launch;
        local *CUDA::DriverAPI::_launch = sub (@args) {
            @lengths = map { length } @{ $args[2] };
            $launch->(@args);
        };
        ok lives {
            $unchecked->launch(grid => 1, block => 32, args => [ $buffer, [ i32 => 2 ], [ f32 => 1 ] ]);
            $dev->synchronize;
        }, 'a short argument launches';
    }
    is \@lengths, [ (32764) x 3 ], 'every argument is padded to the largest parameter size';
};

subtest 'numbers that C types cannot hold are refused' => sub {
    like dies { CUDA::DriverAPI->device('4294967296') }, qr/Invalid device ordinal: 4294967296 at \Q${\__FILE__}\E/,
        'not device 0 again';
    like dies { $dev->attribute('4294967297') },           qr/Unknown device attribute: 4294967297/;
    like dies { $dev->limit('4294967296') },               qr/Unknown limit: 4294967296/;
    like dies { $scale->attribute('4294967296') },         qr/Unknown kernel attribute: 4294967296/;
    like dies { $dev->stream(priority => '-2147483649') }, qr/Invalid priority: -2147483649/;
    ok lives { $dev->stream(priority => '-2147483648') }, 'the smallest int is a priority';
    like dies { $dev->wrap_buffer(ptr => '18446744073709551616', size => 1) },    qr/Invalid pointer/;
    like dies { $dev->wrap_buffer(ptr => 4096, size => '18446744073709551616') }, qr/Invalid buffer size/;

    my $ptr = $program->kernel('scale', signature => [qw(ptr i32 f64)]);
    like dies { $ptr->launch(grid => 1, block => 1, args => [ '18446744073709551616', 0, 1 ]) },
        qr/Argument 0 of scale must be a buffer or a device pointer/;

    # Reading more than a Perl string can hold croaks instead of aborting.
    my $huge = $dev->wrap_buffer(ptr => 4096, size => '18446744073709551615');
    like dies { $huge->read(size => '9223372036854775808') },  qr/Cannot allocate 9223372036854775808 bytes/;
    like dies { $huge->read(size => '18446744073709551615') }, qr/Cannot allocate 18446744073709551615 bytes/;
    like dies { $huge->read(size => '4611686018427387904') },
        qr/Out of memory: cannot allocate 4611686018427387904 bytes/, 'more than the host has';
};

subtest 'string arguments' => sub {
    my $line   = qr/ at \Q${\__FILE__}\E line \d+\.$/;
    my $wide   = "\x{263a}";
    my $buffer = $dev->buffer(size => 8);
    like dies { $buffer->write($wide) },       qr/Wide character in subroutine entry$line/, 'write names the caller';
    like dies { $dev->buffer(data => $wide) }, qr/Wide character in subroutine entry$line/, 'buffer';
    like dies { $dev->host_buffer(data => $wide) }, qr/Wide character in subroutine entry$line/, 'host_buffer';
    like dies { $dev->host_buffer(size => 8)->write($wide) }, qr/Wide character in subroutine entry$line/,
        'host buffer write';
    like dies { $dev->load($wide) },                     qr/Wide character in subroutine entry$line/, 'load';
    like dies { $dev->link_code([ { ptx => $wide } ]) }, qr/Wide character in subroutine entry$line/, 'link_code';

    like dies { $dev->compile(undef) },                                  qr/The source is required$line/;
    like dies { $dev->compile("int x;\0junk") },                         qr/The source cannot contain a NUL byte/;
    like dies { $program->kernel("scale\0junk") },                       qr/A kernel name cannot contain a NUL byte/;
    like dies { $program->global("x\0junk") },                           qr/A variable name cannot contain a NUL byte/;
    like dies { $dev->compile('int x;', name_expressions => ["f\0x"]) }, qr/Invalid name expression/;
    like dies { $buffer->read_array(type => "u8\0junk", dims => [1]) },  qr/Unknown array element type/;
    like dies { $buffer->write_array([1], type => "u8\0junk") },         qr/Unknown array element type/;
    like dies { $buffer->write(undef) },                                 qr/No data to write$line/;

    my $stream = $dev->stream;
    like dies { $stream->record('x') },                 qr/Expected a CUDA::DriverAPI::Event$line/;
    like dies { $stream->record(bless {}, 'Foreign') }, qr/Expected a CUDA::DriverAPI::Event/;

    # A path is used as Perl stores it, as for file tests.
    my $dir  = File::Temp->newdir;
    my $path = "$dir/\x{e9}.ptx";
    utf8::upgrade($path);    # as with `use utf8` and a literal name
    my $ptx = $dev->compile('extern "C" __global__ void k() {}',
        options => [ '--gpu-architecture=compute_80', '--relocatable-device-code=true' ])->image;
    open my $fh, '>:raw', $path or die "$path: $!";
    print {$fh} $ptx;
    close $fh;
    ok lives { $dev->link_code([ { file => $path } ])->kernel('k') }, 'link_code finds a non-ASCII file';
};

subtest 'empty arrays have a bounded number of rows' => sub {
    my $buffer = $dev->buffer(size => 4);

    is $buffer->read_array(type => 'f32', dims => [ 3, 0 ]),                    [ [], [], [] ], 'a few empty rows';
    is scalar @{ $buffer->read_array(type => 'f32', dims => [ 100, 100, 0 ]) }, 100, 'up to 65536 for a small buffer';
    is $buffer->read_array(type => 'f32', dims => [ 0, 1_000_000_000 ]),        [],  'no rows';
    like dies { $buffer->read_array(type => 'f32', dims => [ 1_000_000_000, 0 ]) },
        qr/dims \[1000000000 0\] describe 1000000000 empty rows, more than the limit of 65536/;
    like dies { $buffer->read_array(type => 'f32', dims => [ 1_000_000_000, 0, 5 ]) },
        qr/describe 1000000000 empty rows/, 'a zero in the middle';

    my $large = $dev->buffer(size => 100_000);
    is scalar @{ $large->read_array(type => 'u8', dims => [ 100_000, 0 ]) }, 100_000, 'one row per byte';
};

subtest 'a forked child leaves the parent\'s objects alone' => sub {
    my $buffer = $dev->buffer(size => 8);
    $buffer->write_array([ 1, 2 ], type => 'f32');
    my $stderr = File::Temp->new;

    my $pid = fork // die "fork: $!";
    if ($pid == 0) {
        open STDERR, '>&', $stderr or die $!;
        my $error = dies { $buffer->read };
        print STDERR "unexpected: ", $error // 'no error', "\n"
            unless ($error // '') =~ /CUDA objects cannot be used in a forked child process/;
        undef $buffer;
        undef $program;
        undef $scale;
        $dev->destroy;
        POSIX::_exit(0);    # skip Test2's END blocks in the child
    }
    waitpid $pid, 0;
    is $?,                                                                    0,  'the child exited cleanly';
    is do { local $/; open my $fh, '<', $stderr->filename or die $!; <$fh> }, '', 'nothing on its STDERR';

    is $buffer->read_array(type => 'f32', dims => [2]), [ 1, 2 ], 'the parent\'s buffer still works';
    $scale->launch(grid => 1, block => 32, args => [ $buffer, [ i32 => 2 ], [ f64 => 2 ] ]);
    is $buffer->read_array(type => 'f32', dims => [2]), [ 2, 4 ], 'and so does its program';
};

done_testing;
