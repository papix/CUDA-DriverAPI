package CUDA::DriverAPI::Device;
use v5.40;
use Carp ();

our $VERSION = "0.02";

# Created by CUDA::DriverAPI->device. Retains the device's primary context
# and tracks what was allocated or loaded through it, so that destroy can
# release everything.
sub _new ($class, $ordinal) {
    Carp::croak("Invalid device ordinal: $ordinal") unless defined $ordinal && $ordinal =~ /\A[0-9]+\z/;

    my $self = bless {
        ordinal     => 0 + $ordinal,
        context     => undef,
        allocations => {},    # device pointer => size in bytes
        libraries   => {},    # library key => CUlibrary
        owners      => {},    # device pointer or library key => token of its Buffer/Program
    }, $class;
    $self->{context} = CUDA::DriverAPI::_init($self->{ordinal});
    $self->{pid}     = $$;
    return $self;
}

sub ordinal ($self) { return $self->{ordinal} }

sub name ($self) {
    return $self->{name} //= CUDA::DriverAPI::_device_name($self->_context, $self->{ordinal});
}

sub compute_capability ($self) {
    return CUDA::DriverAPI::_compute_capability($self->_context, $self->{ordinal});
}

sub total_memory ($self) {
    return CUDA::DriverAPI::_device_total_memory($self->_context, $self->{ordinal});
}

sub memory_info ($self) {
    return CUDA::DriverAPI::_memory_info($self->_context);
}

sub synchronize ($self) {
    CUDA::DriverAPI::_synchronize($self->_context);
    return;
}

sub buffer ($self, %args) {
    my ($data, $size) = @args{qw(data size)};
    Carp::croak("Specify exactly one of data or size") unless defined($data) xor defined($size);
    _check_keys(\%args, qw(data size));

    $size //= CUDA::DriverAPI::_byte_length($data);
    $size = _size($size, 'buffer size');

    # The driver allocates nothing for 0 bytes. An empty buffer gets one byte
    # behind its pointer, but every size-checked method sees 0 bytes.
    my $ptr = CUDA::DriverAPI::_malloc($self->_context, $size == 0 ? 1 : $size);
    $self->{allocations}{$ptr} = $size;
    my $buffer = CUDA::DriverAPI::Buffer->_new($self, $ptr, $size, token => $self->_own($ptr));
    $buffer->write($data) if defined $data;
    return $buffer;
}

sub wrap_buffer ($self, %args) {
    _check_keys(\%args, qw(ptr size));
    my $ptr  = _size($args{ptr}  // Carp::croak("ptr is required"),  'pointer');
    my $size = _size($args{size} // Carp::croak("size is required"), 'buffer size');
    Carp::croak("ptr must not be 0") unless $ptr;
    $self->_context;
    return CUDA::DriverAPI::Buffer->_new($self, $ptr, $size, external => true);
}

sub compile ($self, $source, %args) {
    _check_keys(\%args, qw(name options));
    my $options = $args{options} // [];
    Carp::croak("options must be an array reference") unless ref $options eq 'ARRAY';

    my @options = @$options;
    push @options, $self->_default_arch
        unless grep { /\A(?:-arch|--gpu-architecture)\b/ } @options;

    # After the caller's options, so that their -I directories come first.
    push @options, map { "--include-path=$_" } _toolkit_include_dirs();

    my ($image, $log) = CUDA::DriverAPI::_compile($source, $args{name} // 'kernel.cu', \@options);
    return $self->_program(CUDA::DriverAPI::_load_library_data($self->_context, $image), $image, $log);
}

sub load ($self, $image) {
    Carp::croak("The image is empty") unless defined $image && length $image;
    return $self->_program(CUDA::DriverAPI::_load_library_data($self->_context, $image), $image, '');
}

sub load_file ($self, $path) {
    Carp::croak("No such file: $path") unless defined $path && -f $path;
    return $self->_program(CUDA::DriverAPI::_load_library($self->_context, $path), undef, '');
}

sub destroy ($self) {
    my $ctx = delete $self->{context} or return false;

    # A forked child inherits the objects but not a usable CUDA context:
    # drop them without calling the driver, which belongs to the parent.
    unless ($self->_in_owner_process) {
        $self->@{qw(allocations libraries owners)} = ({}, {}, {});
        return true;
    }

    # Release everything even if a step fails (e.g. a sticky kernel error),
    # then report the first failure.
    my @errors;
    my $attempt = sub ($code, @args) {
        try {
            $code->(@args);
        }
        catch ($e) {
            push @errors, $e;
        }
        return;
    };
    $attempt->(\&CUDA::DriverAPI::_synchronize,    $ctx);
    $attempt->(\&CUDA::DriverAPI::_free,           $ctx, $_) for keys %{ $self->{allocations} };
    $attempt->(\&CUDA::DriverAPI::_unload_library, $ctx, $_) for values %{ $self->{libraries} };
    $attempt->(\&CUDA::DriverAPI::_destroy,        $self->{ordinal});
    $self->@{qw(allocations libraries owners)} = ({}, {}, {});

    die $errors[0] if @errors;
    return true;
}

sub DESTROY ($self) {
    $self->destroy;
    return;
}

# Driver handles must not be shared with cloned interpreters (ithreads),
# otherwise each clone would free them again in DESTROY.
sub CLONE_SKIP { return 1 }

sub _context ($self) {
    my $ctx = $self->{context} // Carp::croak("The device has already been destroyed");
    Carp::croak("CUDA objects cannot be used in a forked child process; call CUDA::DriverAPI->device there")
        unless $self->_in_owner_process;
    return $ctx;
}

sub _in_owner_process ($self) {
    return defined $self->{pid} && $self->{pid} == $$;
}

sub _check_keys ($args, @known) {
    my %known   = map       { $_ => 1 } @known;
    my @unknown = sort grep { !$known{$_} } keys %$args;
    Carp::croak("Unknown argument: @unknown") if @unknown;
    return;
}

# A non-negative integer without leading zeros. Large values stay strings, so
# sizes beyond 2**53 keep every digit.
sub _size ($value, $what) {
    Carp::croak("Invalid $what: " . ($value // 'undef')) unless defined $value && $value =~ /\A[0-9]+\z/;
    return $value =~ s/\A0+(?=[0-9])//r;
}

# Buffers and Programs identify their resource by a token as well as by its
# address: the driver reuses addresses, so after free or destroy a stale object
# could otherwise release or use a newer allocation at the same address.
my $last_token = 0;

sub _own ($self, $handle) {
    return $self->{owners}{$handle} = ++$last_token;
}

sub _owns ($self, $handle, $token) {
    return defined $token && ($self->{owners}{$handle} // 0) == $token;
}

# Called by Buffer and Program when they go away. A no-op once the context or
# the resource has already been released (e.g. by destroy).
sub _release_allocation ($self, $ptr, $token) {
    return unless $self->_owns($ptr, $token);
    delete $self->{owners}{$ptr};
    my $size = delete $self->{allocations}{$ptr};
    CUDA::DriverAPI::_free($self->{context}, $ptr) if defined $size && $self->{context} && $self->_in_owner_process;
    return;
}

sub _release_library ($self, $key, $token) {
    return unless $self->_owns($key, $token);
    delete $self->{owners}{$key};
    my $library = delete $self->{libraries}{$key} // return;
    CUDA::DriverAPI::_unload_library($self->{context}, $library) if $self->{context} && $self->_in_owner_process;
    return;
}

sub _program ($self, $library, $image, $log) {
    my $key = "library:$library";
    $self->{libraries}{$key} = $library;
    return CUDA::DriverAPI::Program->_new($self, $library, $key, $self->_own($key), $image, $log);
}

# The toolkit's header directories, found when the module was built and saved
# by builder/MyBuilder.pm in the generated CUDA::DriverAPI::ConfigData.
sub _toolkit_include_dirs () {
    state $dirs = do {
        my $saved =
            eval { require CUDA::DriverAPI::ConfigData; CUDA::DriverAPI::ConfigData->config('nvrtc_include_dirs') };
        [ grep { -d } @{ $saved // [] } ];
    };
    return @$dirs;
}

# Compile for the device's own architecture (cubin, no JIT) when NVRTC supports
# it; otherwise emit PTX for the newest older architecture and let the driver
# JIT-compile it.
sub _default_arch ($self) {
    return $self->{default_arch} //= $self->_find_default_arch;
}

sub _find_default_arch ($self) {
    my ($major, $minor) = $self->compute_capability;
    my $device = $major * 10 + $minor;
    my @archs  = CUDA::DriverAPI::_nvrtc_supported_archs();

    return "--gpu-architecture=sm_$device" if grep { $_ == $device } @archs;
    my ($newest) = sort { $b <=> $a } grep { $_ < $device } @archs;
    Carp::croak("NVRTC supports no architecture for compute capability $major.$minor") unless $newest;
    return "--gpu-architecture=compute_$newest";
}

1;

__END__

=encoding utf-8

=for stopwords NVRTC PTX cubin fatbin JIT

=head1 NAME

CUDA::DriverAPI::Device - A CUDA device and its primary context

=head1 SYNOPSIS

    my $dev = CUDA::DriverAPI->device(0);
    say $dev->name, ': compute capability ', join '.', $dev->compute_capability;

    my $buffer  = $dev->buffer(size => 4096);
    my $program = $dev->compile($source);

=head1 DESCRIPTION

Returned by L<CUDA::DriverAPI/device>. It retains the device's primary
context (shared with the CUDA Runtime API and with every other object for the
same device) and allocates memory and loads code on it.

Buffers and programs keep their device object alive. The context is released
when the device object and everything created from it have gone out of scope,
or by C<destroy>.

=head1 METHODS

=head2 Queries

=over 4

=item C<< $dev->ordinal >>

The device ordinal given to L<CUDA::DriverAPI/device>.

=item C<< $dev->name >>

The product name, e.g. C<NVIDIA GeForce RTX 4070 SUPER>.

=item C<< $dev->compute_capability >>

C<($major, $minor)>, e.g. C<(8, 9)>.

=item C<< $dev->total_memory >>

The device memory in bytes.

=item C<< $dev->memory_info >>

C<($free, $total)> device memory in bytes, as the driver sees it now.

=back

=head2 Memory

=over 4

=item C<< $dev->buffer(size => $bytes) >>

=item C<< $dev->buffer(data => $bytes) >>

Allocates device memory and returns a L<CUDA::DriverAPI::Buffer>, freed when
it goes out of scope. With C<data>, the memory is C<length($bytes)> bytes and
initialized with C<$bytes>; with C<size>, it is uninitialized. A size of 0
gives an empty buffer.

=item C<< $dev->wrap_buffer(ptr => $ptr, size => $bytes) >>

Returns a L<CUDA::DriverAPI::Buffer> for device memory allocated elsewhere
(e.g. by another library on the same context). It is never freed by this
module, and the caller must keep the memory alive while the buffer is used.

=back

=head2 Code

=over 4

=item C<< $dev->compile($source, %args) >>

Compiles CUDA C++ source with NVRTC, loads it and returns a
L<CUDA::DriverAPI::Program>.

C<name> is the file name shown in compiler messages (default: C<kernel.cu>).
C<options> is an array reference of NVRTC options such as C<-std=c++20>.
Unless it contains C<--gpu-architecture>, the code is compiled for the
device's own architecture (a cubin), or for the newest older virtual
architecture NVRTC knows (PTX, compiled by the driver). The headers of the
CUDA Toolkit the module was built with (e.g. C<cuda_fp16.h>,
C<< cuda/std/... >>) are found without options; directories given with C<-I>
are searched first. (For a toolkit installed into F</usr> by distribution
packages only F</usr/include/cccl> is added, since F</usr/include> also holds
host headers; pass C<-I/usr/include> yourself if a kernel needs headers from
there.)

A compile error dies with a L<CUDA::DriverAPI::Error> whose C<log> holds the
compiler output.

=item C<< $dev->load($image) >>

Loads a compiled image (cubin, fatbin or PTX, e.g. a saved
C<< $program->image >>) and returns a L<CUDA::DriverAPI::Program>. Use it to
cache compiled code across processes, keyed by C<compute_capability>. The
driver loads code lazily, so an invalid image is reported when a kernel is
first looked up in it.

=item C<< $dev->load_file($path) >>

The same for a cubin, fatbin or PTX file.

=back

=head2 Synchronization and lifetime

=over 4

=item C<< $dev->synchronize >>

Waits until all work queued on the device has finished, and reports an error
raised by a kernel.

=item C<< $dev->destroy >>

Waits for pending work, frees all memory and unloads all code of this object,
and releases the primary context. Buffers and programs created from it can no
longer be used. Called automatically when the object and everything created
from it have gone out of scope. Returns false if already destroyed.

=back

=cut
