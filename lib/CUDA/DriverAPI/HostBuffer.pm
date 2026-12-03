package CUDA::DriverAPI::HostBuffer;
use v5.40;
use Carp ();
use parent -norequire, 'CUDA::DriverAPI::Memory';

our $VERSION = "v0.0.1";

# Created by CUDA::DriverAPI::Device->host_buffer: page-locked host memory,
# which the device copies to and from asynchronously.
sub _new ($class, $device, $ptr, $size, $key, $token) {
    return bless { device => $device, ptr => $ptr, size => $size, key => $key, token => $token }, $class;
}

sub device ($self) {
    return $self->{device} // Carp::croak("The host buffer has already been freed");
}

sub free ($self) {
    my $device = delete $self->{device} or return false;
    $device->_release_resource($self->{key}, $self->{token});
    return true;
}

sub DESTROY ($self) {
    $self->free;
    return;
}

sub CLONE_SKIP { return 1 }

sub _device ($self) {
    my $device = $self->{device} // Carp::croak("The host buffer has already been freed");
    Carp::croak("The host buffer has already been freed") unless $device->_owns($self->{key}, $self->{token});
    $device->_context;    # croaks in a forked child
    return $device;
}

# The device, after every asynchronous copy from or to this memory has
# finished. A stream stays waited for until its event has synchronized, so an
# error does not skip the wait next time.
sub _ready ($self) {
    my $device = $self->_device;
    return $device unless %{ $self->{waiting} // {} };
    CUDA::DriverAPI::Graph::_refuse('Waiting for a copy of a host buffer');
    for my $handle (sort keys %{ $self->{waiting} }) {
        CUDA::DriverAPI::_event_synchronize($device->_context, $self->{waiting}{$handle}{handle});
        delete $self->{waiting}{$handle};    # and its event, so they do not pile up
    }
    return $device;
}

# Asynchronous copies from or to this memory record an event on their stream
# (one per stream, so copies on several streams are all waited for).
# _pending_event runs before the copy is queued and does everything that can
# fail; _record_pending runs after it. During a capture nothing runs yet: the
# buffer is noted for Graph->launch instead.
sub _pending_event ($self, $handle) {
    return if $CUDA::DriverAPI::Graph::KEEP;
    my $device = $self->_device;
    return [ $device->_context, $self->{waiting}{$handle} // $device->event(timing => 0) ];
}

sub _record_pending ($self, $handle, $pending) {
    unless ($pending) {
        $CUDA::DriverAPI::Graph::COPIED->{ refaddr $self } = $self if $CUDA::DriverAPI::Graph::COPIED;
        return;
    }
    my ($ctx, $event) = @$pending;

    # Waiting before the record succeeded is harmless: an event never
    # recorded counts as completed.
    $self->{waiting}{$handle} = $event;
    CUDA::DriverAPI::_event_record($ctx, $event->{handle}, $handle);
    return;
}

# The host pointer to copy from or to with $device.
sub _host_ptr ($self, $device) {
    my $own = $self->_device;
    Carp::croak("The host buffer belongs to device " . $own->ordinal . ", not " . $device->ordinal)
        unless $own->ordinal == $device->ordinal;
    return $self->{ptr};
}

sub _check_stream ($self, $stream) {
    Carp::croak("A host buffer is read and written directly, without a stream") if defined $stream;
    return;
}

sub _put ($self, $data, $offset, $stream) {
    $self->_ready;
    CUDA::DriverAPI::_host_write($self->{ptr} + $offset, $data);
    return;
}

sub _get ($self, $offset, $size, $stream) {
    $self->_ready;
    return CUDA::DriverAPI::_host_read($self->{ptr} + $offset, $size);
}

sub _get_into ($self, $ref, $stream) {
    $self->_ready;
    CUDA::DriverAPI::_host_read_into($self->{ptr}, $$ref, $self->{size});
    return;
}

sub _array_put ($self, $array, $type, $rank, $stream) {
    my $device = $self->_ready;
    return CUDA::DriverAPI::_write_array($device->_context, $self->{ptr}, $self->{size}, $array, $type, $rank, 0, 1);
}

sub _array_get ($self, $type, $dims, $into, $stream) {
    my $device = $self->_ready;
    return CUDA::DriverAPI::_read_array($device->_context, $self->{ptr}, $self->{size}, $type, $dims, $into, 0, 1);
}

1;

__END__

=encoding utf-8

=for stopwords ndarray ndarrays

=head1 NAME

CUDA::DriverAPI::HostBuffer - Page-locked host memory for asynchronous copies

=head1 SYNOPSIS

    my $stream = $dev->stream;
    my $host   = $dev->host_buffer(size => 4 * $n);
    my $buffer = $dev->buffer(size => 4 * $n);

    $host->write_array(\@values, type => 'f32');
    $buffer->copy_from($host, stream => $stream);    # returns at once
    $kernel->launch(%config, args => [ $buffer, $n ], stream => $stream);
    $buffer->copy_to($host, stream => $stream);
    my $result = $host->read_array(type => 'f32', dims => [$n]);

=head1 DESCRIPTION

Host memory allocated by L<CUDA::DriverAPI::Device/host_buffer>. The driver
copies page-locked memory without staging it, so
L<CUDA::DriverAPI::Buffer/copy_from> and L<CUDA::DriverAPI::Buffer/copy_to>
with a host buffer return before the copy has finished and overlap with work
on other streams.

Reading or writing a host buffer waits first for the copies queued from or to
it (including those of a L<CUDA::DriverAPI::Graph> launch), so it never sees
or changes memory a copy is still using; the stream does not have to be
synchronized by hand. The memory
is freed when the object goes out of scope; that waits for the device first.

=head1 METHODS

C<write>, C<read>, C<write_array> and C<read_array> work as for
L<CUDA::DriverAPI::Buffer>, including L<PDL> ndarrays, but access the host
memory directly and take no C<stream>.

=over 4

=item C<< $host->ptr >>

The host address.

=item C<< $host->size >>

The size in bytes.

=item C<< $host->device >>

The L<CUDA::DriverAPI::Device> it was allocated through.

=item C<< $host->free >>

Waits for the device and frees the memory now. Returns false if already
freed.

=back

=cut
