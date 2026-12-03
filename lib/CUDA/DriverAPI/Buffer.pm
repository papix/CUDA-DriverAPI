package CUDA::DriverAPI::Buffer;
use v5.40;
use Carp ();

our $VERSION = "0.02";

my $MAX_EMPTY_ROWS = 65536;

# Created by CUDA::DriverAPI::Device->buffer (token: owns its allocation),
# ->wrap_buffer (external: owns nothing) and Buffer->slice (parent: a view
# into another buffer, kept alive by this one). Every buffer holds its device
# object, so that the device outlives it.
sub _new ($class, $device, $ptr, $size, %how) {
    return bless { device => $device, ptr => $ptr, size => $size, %how }, $class;
}

sub ptr  ($self) { return $self->{ptr} }
sub size ($self) { return $self->{size} }

sub device ($self) {
    return $self->{device} // Carp::croak("The buffer has already been freed");
}

sub slice ($self, $offset, $size = undef) {
    $self->_device;
    $offset = CUDA::DriverAPI::Device::_size($offset, 'offset');
    Carp::croak("Offset $offset is outside the buffer of $self->{size} bytes") if $offset > $self->{size};
    $size = CUDA::DriverAPI::Device::_size($size // $self->{size} - $offset, 'size');
    $self->_check_range($offset, $size);
    return __PACKAGE__->_new($self->{device}, $self->{ptr} + $offset, $size, parent => $self);
}

sub write ($self, $data, %args) {
    my $offset = $args{offset} // 0;
    my $length = CUDA::DriverAPI::_byte_length($data);
    $self->_check_range($offset, $length);
    CUDA::DriverAPI::_transfer_h2d($self->_device->_context, $data, $self->{ptr} + $offset, $length);
    return $self;
}

sub read ($self, %args) {
    my $offset = $args{offset} // 0;
    my $size   = $args{size}   // ($offset =~ /\A[0-9]+\z/ && $offset < $self->{size} ? $self->{size} - $offset : 0);
    $self->_check_range($offset, $size);
    return CUDA::DriverAPI::_read($self->_device->_context, $self->{ptr} + $offset, $size);
}

sub write_array ($self, $array, %args) {
    return $self->_write_pdl($array, %args) if _is_pdl($array);

    my $type = $args{type} // Carp::croak("type is required");
    my $rank = $args{rank} // 1;
    Carp::croak("Invalid rank: $rank (expected 1 to 3)") unless $rank =~ /\A[1-3]\z/;

    return CUDA::DriverAPI::_write_array($self->_device->_context, $self->{ptr}, $self->{size}, $array, $type, $rank);
}

sub read_array ($self, %args) {
    my $type = $args{type} // Carp::croak("type is required");
    my $dims = $args{dims} // Carp::croak("dims is required");
    my $as   = $args{as}   // (_is_pdl($args{into}) ? 'pdl' : 'array');
    Carp::croak("dims must be an array reference of 1 to 3 sizes")
        unless ref $dims eq 'ARRAY' && @$dims >= 1 && @$dims <= 3;
    for my $dim (@$dims) {
        Carp::croak("Invalid dimension: " . ($dim // 'undef')) unless defined $dim && $dim =~ /\A[0-9]+\z/;
    }
    Carp::croak("as must be 'array' or 'pdl'") unless $as eq 'array' || $as eq 'pdl';
    Carp::croak("into is an ndarray, which as => 'array' cannot fill") if $as eq 'array' && _is_pdl($args{into});

    return $self->_read_pdl($type, $dims, $args{into}) if $as eq 'pdl';

    # A nested array gets the rows before its first zero size even when it is
    # empty, which the size check does not bound. Allow as many rows as the
    # buffer has bytes (data that fits never has more), or 65536.
    my $rows = 1;
    for my $dim (@$dims) {
        if ($dim == 0) {
            my $limit = $self->{size} > $MAX_EMPTY_ROWS ? $self->{size} : $MAX_EMPTY_ROWS;
            Carp::croak("dims [@$dims] describe $rows empty rows, more than the limit of $limit") if $rows > $limit;
            last;
        }
        $rows *= $dim;
    }

    return CUDA::DriverAPI::_read_array($self->_device->_context, $self->{ptr}, $self->{size}, $type, $dims,
        $args{into});
}

sub fill ($self, $byte = 0) {
    Carp::croak("Invalid byte: $byte") unless $byte =~ /\A[0-9]+\z/ && $byte <= 255;
    CUDA::DriverAPI::_memset($self->_device->_context, $self->{ptr}, $byte, $self->{size}) if $self->{size};
    return $self;
}

sub free ($self) {
    my $device = delete $self->{device} or return false;
    $device->_release_allocation($self->{ptr}, $self->{token}) if defined $self->{token};
    delete $self->{parent};
    return true;
}

sub DESTROY ($self) {
    $self->free;
    return;
}

sub CLONE_SKIP { return 1 }

# The device, as long as this buffer's memory is still alive: an owned
# allocation is gone after free and after $device->destroy; a view is alive
# as long as its parent.
sub _device ($self) {
    my $device = $self->{device} // Carp::croak("The buffer has already been freed");
    if (defined $self->{token}) {
        Carp::croak("The buffer has already been freed") unless $device->_owns($self->{ptr}, $self->{token});
    }
    elsif ($self->{parent}) {
        $self->{parent}->_device;
    }
    $device->_context;    # croaks after destroy and in a forked child
    return $device;
}

# The pointer to pass to a kernel launched on $device. Every object for the
# same ordinal shares the primary context, where the pointer is valid.
sub _kernel_ptr ($self, $device) {
    Carp::croak("The buffer belongs to device " . $self->_device->ordinal . ", not " . $device->ordinal)
        unless $self->_device->ordinal == $device->ordinal;
    return $self->{ptr};
}

# ---------------------------------------------------------------------------
# PDL support. PDL is optional: nothing here loads it unless the caller passes
# an ndarray or asks for one with `as => 'pdl'`. An ndarray stores its
# elements contiguously with dimension 0 varying fastest, which is exactly the
# row-major layout of write_array/read_array with the dimensions reversed, so
# the data is copied to and from the device without per-element conversion.
# ---------------------------------------------------------------------------

# Element types and the PDL type names that store them.
#<<< keep the pairs aligned
my %PDL_TYPE_OF = (
    i8  => 'sbyte',    u8  => 'byte',
    i16 => 'short',    u16 => 'ushort',
    i32 => 'long',     u32 => 'ulong',
    i64 => 'longlong', u64 => 'ulonglong',
    f32 => 'float',    f64 => 'double',
);
#>>>
my %ELEM_TYPE_OF = reverse %PDL_TYPE_OF;

sub _is_pdl ($value) {
    return blessed($value) && $value->isa('PDL');
}

sub _elem_type_of_pdl ($pdl) {
    my $name = "" . $pdl->type;
    $name = _indx_type() if $name eq 'indx';
    return $ELEM_TYPE_OF{$name} // Carp::croak("Unsupported ndarray type: " . $pdl->type);
}

# indx is a signed integer as wide as a pointer.
sub _indx_type () {
    return PDL::Core::howbig(PDL::indx()) == 8 ? 'longlong' : 'long';
}

sub _check_array_size ($self, $bytes) {
    Carp::croak("Array of $bytes bytes exceeds the buffer of $self->{size} bytes") if $bytes > $self->{size};
    return;
}

sub _write_pdl ($self, $pdl, %args) {
    my @dims = reverse $pdl->dims;
    Carp::croak("Invalid rank: " . @dims . " (expected 1 to 3)") unless @dims >= 1 && @dims <= 3;
    Carp::croak("rank $args{rank} does not match the ndarray's " . @dims . " dimensions")
        if defined $args{rank} && $args{rank} != @dims;

    my $type = $args{type}         // _elem_type_of_pdl($pdl);
    my $want = $PDL_TYPE_OF{$type} // Carp::croak("Unknown array element type: $type");
    $pdl = $pdl->convert(PDL::Type->new($want)) if _elem_type_of_pdl($pdl) ne $type;
    $pdl->make_physical;    # slices and other views get their own data

    # Hand the ndarray's own data string to XS: no copy on the host.
    my $data = $pdl->get_dataref;
    $self->_check_array_size(length $$data);
    CUDA::DriverAPI::_transfer_h2d($self->_device->_context, $$data, $self->{ptr}, $self->{size});
    return \@dims;
}

sub _read_pdl ($self, $type, $dims, $into) {
    my $pdl_type = $PDL_TYPE_OF{$type} // Carp::croak("Unknown array element type: $type");
    my @pdl_dims = reverse @$dims;

    if (defined $into) {
        Carp::croak("into must be an ndarray when reading as 'pdl'") unless _is_pdl($into);
        Carp::croak("into holds " . $into->type . ", expected $pdl_type for $type")
            unless _elem_type_of_pdl($into) eq $type;
    }
    else {
        eval { require PDL::Lite; 1 } or Carp::croak("PDL is required for as => 'pdl': $@");
    }

    # Check the size before allocating or reshaping anything.
    my $bytes = PDL::Core::howbig(PDL::Type->new($pdl_type));
    $bytes *= $_ for @$dims;
    $self->_check_array_size($bytes);

    my $pdl = $into // PDL->new_from_specification(PDL::Type->new($pdl_type), @pdl_dims);
    $pdl->reshape(@pdl_dims) unless "@{[ $pdl->dims ]}" eq "@pdl_dims";
    $pdl->make_physical;

    my $data = $pdl->get_dataref;
    CUDA::DriverAPI::_transfer_d2h($self->_device->_context, $self->{ptr}, $$data, $self->{size});
    $pdl->upd_data;
    return $pdl;
}

sub _check_range ($self, $offset, $size) {
    for my $value ($offset, $size) {
        Carp::croak("Invalid offset or size: $value") unless $value =~ /\A[0-9]+\z/;
    }
    Carp::croak("Range $offset..@{[ $offset + $size ]} is outside the buffer of $self->{size} bytes")
        if $offset + $size > $self->{size};
    return;
}

1;

__END__

=encoding utf-8

=for stopwords ndarray ndarrays

=head1 NAME

CUDA::DriverAPI::Buffer - Device memory freed automatically

=head1 SYNOPSIS

    my $buffer = $dev->buffer(size => 4 * 1024);
    $buffer->write(pack('f*', 1 .. 1024));
    my @values = unpack('f*', $buffer->read);

    my $second_half = $buffer->slice(2048);

=head1 DESCRIPTION

A block of device memory allocated by L<CUDA::DriverAPI::Device/buffer>. It
is freed when the object goes out of scope, and can be passed directly as a
kernel argument (see L<CUDA::DriverAPI::Kernel>).

Views made by C<slice> and buffers made by
L<CUDA::DriverAPI::Device/wrap_buffer> do not own their memory: a view keeps
its parent buffer alive, and a wrapped buffer is never freed by this module.

=head1 METHODS

=over 4

=item C<< $buffer->ptr >>

The device pointer.

=item C<< $buffer->size >>

The size in bytes.

=item C<< $buffer->device >>

The L<CUDA::DriverAPI::Device> the memory belongs to.

=item C<< $buffer->slice($offset [, $size]) >>

Returns a buffer for C<$size> bytes (default: up to the end) starting
C<$offset> bytes in. It shares the memory, keeps this buffer alive, and works
everywhere a buffer does, including as a kernel argument.

=item C<< $buffer->write($bytes, offset => $offset) >>

Copies C<$bytes> to the buffer, starting C<$offset> bytes in (default: 0).
Returns the buffer.

=item C<< $buffer->read(offset => $offset, size => $size) >>

Returns C<$size> bytes copied from the buffer, starting C<$offset> bytes in.
By default it reads everything from C<$offset> (default: 0) to the end.

=item C<< $buffer->write_array($array_ref, type => $type, rank => $rank) >>

Converts a rectangular nested array of depth C<$rank> (1 to 3, default 1) to
elements of C<$type> in row-major order and copies them to the start of the
buffer. The conversion runs in C, without building an intermediate string in
Perl. Returns the dimensions as an array reference, e.g. C<[ 1024, 1024 ]>.

C<$type> is one of C<i8>, C<u8>, C<i16>, C<u16>, C<i32>, C<u32>, C<i64>,
C<u64>, C<f32> and C<f64>. C<undef> elements count as 0. It croaks, naming the
index, on a row whose length differs from the first row's, on a row that is
not an array reference, and on a leaf that is a reference.

=item C<< $buffer->write_array($ndarray, type => $type, rank => $rank) >>

The same with a L<PDL> ndarray instead of a nested array. Its data is copied
as is, without per-element conversion. C<type> defaults to the ndarray's own
type (an ndarray of another type is converted first), C<rank> must match its
number of dimensions if given, and slices and other views work. The returned
dimensions are outermost first, i.e. the reverse of C<< $ndarray->dims >>.

=item C<< $buffer->read_array(type => $type, dims => \@dims) >>

=item C<< $buffer->read_array(type => $type, dims => \@dims, into => $array_ref) >>

Copies C<product(@dims)> elements of C<$type> from the start of the buffer
and returns them as a nested array of shape C<@dims> (1 to 3 sizes). With
C<into>, it fills the given array in place instead, reusing its rows and
scalars and resizing every level to C<@dims>, and returns C<$array_ref>.

=item C<< $buffer->read_array(type => $type, dims => \@dims, as => 'pdl') >>

=item C<< $buffer->read_array(type => $type, dims => \@dims, into => $ndarray) >>

The same, returning a new L<PDL> ndarray, or filling the given one in place
(it must already have the matching type and is reshaped to C<@dims>). The
data is copied without per-element conversion, and the ndarray's dimensions
are the reverse of C<@dims>.

=item C<< $buffer->fill($byte) >>

Sets every byte of the buffer to C<$byte> (0 to 255, default 0) and returns
the buffer. Like a kernel launch, it is asynchronous and ordered before later
kernels and reads.

=item C<< $buffer->free >>

Frees the memory now instead of when the object goes out of scope. For a view
or a wrapped buffer it only detaches the object. Returns false if already
freed.

=back

Reads and writes croak when the range does not fit in the buffer.

=head2 Dimensions and PDL

C<dims> always lists the outermost dimension first: a nested array
C<< $m->[$row][$col] >> has C<dims> C<[ $rows, $cols ]>. A PDL ndarray lists
its innermost dimension first, so the same data as an ndarray has
C<< $ndarray->dims >> C<($cols, $rows)>. Both store the elements in the same
order in memory, which is why ndarrays need no conversion.

PDL is optional. Nothing loads it unless an ndarray is passed in or
C<< as => 'pdl' >> is requested, and the methods behave the same with or
without it. Complex and long double ndarrays are not supported.


=cut
