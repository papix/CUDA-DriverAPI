package CUDA::DriverAPI::Kernel;
use v5.40;
use Carp         ();
use Scalar::Util qw(looks_like_number);

our $VERSION = "0.02";

# pack() formats of the kernel argument types, in native byte order. `bytes`
# passes an already packed string (e.g. a struct) as is.
#<<< keep the pairs aligned
my %FORMAT = (
    i8  => 'c', u8  => 'C',
    i16 => 's', u16 => 'S',
    i32 => 'l', u32 => 'L',
    i64 => 'q', u64 => 'Q',
    f32 => 'f', f64 => 'd',
    ptr => 'Q',
);
#>>>
my %SIZE  = map { $_ => length pack $FORMAT{$_}, 0 } keys %FORMAT;
my @TYPES = (sort(keys %FORMAT), 'bytes');

my $MAX_DIM = 4294967295;

# Created by CUDA::DriverAPI::Program->kernel. Keeps its program alive.
sub _new ($class, $program, $name, $function, $sizes, $signature) {
    my $self = bless { program => $program, name => $name, function => $function, sizes => $sizes }, $class;
    $self->_set_signature($signature) if defined $signature;
    return $self;
}

sub name      ($self) { return $self->{name} }
sub program   ($self) { return $self->{program} }
sub signature ($self) { return $self->{signature} ? [ @{ $self->{signature} } ] : undef }

sub launch ($self, %args) {
    my $config = _config(\%args, qw(args stream));
    my $values = $args{args} // [];
    Carp::croak("args must be an array reference") unless ref $values eq 'ARRAY';
    $self->_launch($config, $values, $args{stream});
    return;
}

sub configure ($self, %args) {
    my $config = _config(\%args, qw(stream));
    my $stream = $args{stream};
    return sub (@values) {
        $self->_launch($config, \@values, $stream);
        return;
    };
}

sub _set_signature ($self, $signature) {
    Carp::croak("signature must be an array reference of argument types") unless ref $signature eq 'ARRAY';
    for my $type (@$signature) {
        Carp::croak("Unknown argument type in signature: " . ($type // 'undef') . " (expected one of @TYPES)")
            unless defined $type && ($FORMAT{$type} || $type eq 'bytes');
    }

    if (my $sizes = $self->{sizes}) {
        Carp::croak("Kernel $self->{name} takes " . @$sizes . " arguments, the signature lists " . @$signature)
            unless @$signature == @$sizes;
        for my $i (0 .. $#$sizes) {
            my $type = $signature->[$i];
            next if $type eq 'bytes';
            Carp::croak(
                "Argument $i of $self->{name} is $sizes->[$i] bytes, the signature says $type ($SIZE{$type} bytes)")
                unless $SIZE{$type} == $sizes->[$i];
        }
    }
    $self->{signature} = [@$signature];
    return;
}

# The 7 values of cuLaunchKernel's launch configuration from grid, block and
# shared, plus whatever other keys the caller allows.
sub _config ($args, @other) {
    my %known   = map { $_ => 1 } qw(grid block shared), @other;
    my @unknown = sort grep { !$known{$_} } keys %$args;
    Carp::croak("Unknown launch option: @unknown") if @unknown;

    my @config;
    for my $key (qw(grid block)) {
        my $value = $args->{$key} // Carp::croak("$key is required");
        my @dims =
              ref $value eq 'ARRAY' ? @$value
            : ref $value            ? Carp::croak("$key must be a number or an array reference")
            :                         ($value);
        Carp::croak("$key must have 1 to 3 sizes") unless @dims >= 1 && @dims <= 3;
        for my $dim (@dims) {
            Carp::croak("Invalid $key size: " . ($dim // 'undef'))
                unless defined $dim && $dim =~ /\A[0-9]+\z/ && $dim >= 1 && $dim <= $MAX_DIM;
        }
        push @config, @dims, (1) x (3 - @dims);
    }
    my $shared = $args->{shared} // 0;
    Carp::croak("Invalid shared memory size: $shared") unless $shared =~ /\A[0-9]+\z/ && $shared <= $MAX_DIM;
    push @config, $shared;
    return \@config;
}

sub _launch ($self, $config, $values, $stream) {
    my $device = $self->{program}->_device;
    my $name   = $self->{name};
    my @packed;

    if (my $signature = $self->{signature}) {
        Carp::croak("Kernel $name takes " . @$signature . " arguments, got " . @$values)
            unless @$values == @$signature;
        @packed = map { _pack($device, $name, $_, $signature->[$_], $values->[$_]) } 0 .. $#$values;
    }
    else {
        @packed = map { _pack_untyped($device, $name, $_, $values->[$_]) } 0 .. $#$values;
    }

    # The driver copies as many bytes as the kernel declares for each
    # parameter, so a missing or short argument would be read past its end.
    if (my $sizes = $self->{sizes}) {
        Carp::croak("Kernel $name takes " . @$sizes . " arguments, got " . @packed) unless @packed == @$sizes;
        for my $i (0 .. $#$sizes) {
            my $length = length $packed[$i];
            Carp::croak("Argument $i of $name is $length bytes, the kernel parameter is $sizes->[$i] bytes")
                unless $length == $sizes->[$i];
        }
    }

    CUDA::DriverAPI::_launch($device->_context, $self->{function}, \@packed, $config, $device->_stream_handle($stream));
    return;
}

sub _pack_untyped ($device, $name, $i, $value) {
    return _pack_value($device, $name, $i, 'ptr', $value) if _is_buffer($value);
    if (ref $value eq 'ARRAY' && @$value == 2) {
        my ($type, $inner) = @$value;
        Carp::croak("Unknown type of argument $i of $name: " . ($type // 'undef') . " (expected one of @TYPES)")
            unless defined $type && ($FORMAT{$type} || $type eq 'bytes');
        return _pack_value($device, $name, $i, $type, $inner);
    }
    Carp::croak("Argument $i of $name has no type: pass a buffer or [type => value], or give the kernel a signature");
}

# An argument of a kernel with a signature: a value, or a pair of its type.
sub _pack ($device, $name, $i, $type, $value) {
    if (ref $value eq 'ARRAY') {
        Carp::croak("Argument $i of $name must be a $type value or [$type => value]")
            unless @$value == 2 && defined $value->[0] && $value->[0] eq $type;
        $value = $value->[1];
    }
    return _pack_value($device, $name, $i, $type, $value);
}

sub _pack_value ($device, $name, $i, $type, $value) {
    if ($type eq 'ptr') {
        return pack 'Q', $value->_kernel_ptr($device) if _is_buffer($value);
        Carp::croak("Argument $i of $name must be a buffer or a device pointer")
            unless defined $value && !ref $value && $value =~ /\A[0-9]+\z/;
        return pack 'Q', $value;
    }
    if ($type eq 'bytes') {
        Carp::croak("Argument $i of $name must be a packed string") unless defined $value && !ref $value;
        utf8::downgrade($value, true) or Carp::croak("Argument $i of $name must be a byte string");
        return $value;
    }
    Carp::croak("Argument $i of $name must be a number for $type, got " . ($value // 'undef'))
        unless defined $value && !ref $value && looks_like_number($value);
    return pack $FORMAT{$type}, $value;
}

sub _is_buffer ($value) {
    return blessed($value) && $value->isa('CUDA::DriverAPI::Buffer');
}

sub CLONE_SKIP { return 1 }

1;

__END__

=encoding utf-8

=for stopwords struct

=head1 NAME

CUDA::DriverAPI::Kernel - A kernel function ready to launch

=head1 SYNOPSIS

    my $kernel = $program->kernel('axpy');
    $kernel->launch(
        grid  => [ ($n + 255) >> 8 ],
        block => [256],
        args  => [ [ f32 => 2 ], $x, $y, [ i32 => $n ] ],
    );

    # With a signature, arguments are plain values.
    my $axpy = $program->kernel('axpy', signature => [qw(f32 ptr ptr i32)])
        ->configure(grid => [ ($n + 255) >> 8 ], block => [256]);
    $axpy->(2, $x, $y, $n);

=head1 DESCRIPTION

Returned by L<CUDA::DriverAPI::Program/kernel>. It keeps its program loaded.

Launches are asynchronous: they return without waiting for the kernel.
Reading memory back, synchronizing the stream or the device, and
C<< $dev->destroy >> wait for it, and an error raised by the kernel is
reported by the next of these.

=head1 METHODS

=over 4

=item C<< $kernel->launch(grid => \@grid, block => \@block, shared => $bytes, stream => $stream, args => \@args) >>

Launches the kernel. C<grid> and C<block> are the grid size in blocks and the
block size in threads, each a number or an array reference of 1 to 3 sizes
(missing sizes are 1). C<shared> is the dynamic shared memory in bytes
(default: 0). C<stream> is a L<CUDA::DriverAPI::Stream> (default: the current
stream, see L<CUDA::DriverAPI::Device/with_stream>, or the legacy default
stream). C<args> are the kernel arguments (default: none).

=item C<< $kernel->configure(grid => \@grid, block => \@block, shared => $bytes, stream => $stream) >>

Returns a code reference that launches the kernel with this configuration
and the arguments it is called with. Without C<stream>, each call uses the
stream current at that time.

    my $step = $kernel->configure(grid => [ 64, 64 ], block => [ 16, 16 ]);
    $step->($a, $b) for 1 .. 100;

=item C<< $kernel->name >>

=item C<< $kernel->program >>

=item C<< $kernel->signature >>

The name, the L<CUDA::DriverAPI::Program>, and a copy of the signature (or
C<undef>).

=back

=head2 Arguments

The argument types are C<i8>, C<u8>, C<i16>, C<u16>, C<i32>, C<u32>, C<i64>,
C<u64>, C<f32>, C<f64>, C<ptr> (a device pointer) and C<bytes> (a string
packed by the caller, e.g. with C<pack> for a struct passed by value).

Without a signature, each argument is a L<CUDA::DriverAPI::Buffer> (passed as
its pointer) or a C<< [ $type => $value ] >> pair. A plain number croaks,
since its type is unknown.

With C<< signature => [ @types ] >>, each argument is a plain value of its
type: a number, a buffer or a device pointer for C<ptr>, a string for
C<bytes>. A C<< [ $type => $value ] >> pair is accepted if its type matches.

A buffer must not be freed and must belong to the same device (any device
object for the same ordinal, as they share the primary context). When the
driver can report the kernel's parameters (CUDA 12.4 or later), the number of
arguments and the size of each are checked against them before the launch,
and a signature is checked when the kernel is looked up.

=cut
