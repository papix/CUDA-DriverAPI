package CUDA::DriverAPI::Stream;
use v5.40;
use Carp ();

our $VERSION = "0.02";

# Created by CUDA::DriverAPI::Device->stream. Keeps its device alive and
# destroys the stream when it goes away (queued work still completes).
sub _new ($class, $device, $handle, $key, $token, %info) {
    return bless { device => $device, handle => $handle, key => $key, token => $token, %info }, $class;
}

sub device       ($self) { return $self->{device} // Carp::croak("The stream has already been released") }
sub priority     ($self) { return $self->{priority} }
sub non_blocking ($self) { return $self->{non_blocking} }

sub synchronize ($self) {
    my $device = $self->_device;
    CUDA::DriverAPI::_stream_synchronize($device->_context, $self->{handle});
    return;
}

sub is_done ($self) {
    my $device = $self->_device;
    return CUDA::DriverAPI::_stream_query($device->_context, $self->{handle}) ? true : false;
}

sub wait_for ($self, $event) {
    my $device = $self->_device;
    CUDA::DriverAPI::_stream_wait_event($device->_context, $self->{handle}, _event_handle($event, $device));
    return $self;
}

sub record ($self, $event = undef) {
    my $device = $self->_device;
    $event //= $device->event;
    $event->record($self);
    return $event;
}

sub release ($self) {
    my $device = delete $self->{device} or return false;
    $device->_release_resource($self->{key}, $self->{token});
    return true;
}

sub DESTROY ($self) {
    $self->release;
    return;
}

sub CLONE_SKIP { return 1 }

sub _device ($self) {
    my $device = $self->{device} // Carp::croak("The stream has already been released");
    Carp::croak("The stream has already been released") unless $device->_owns($self->{key}, $self->{token});
    $device->_context;    # croaks in a forked child
    return $device;
}

# The handle to use with $device: streams of the primary context work with
# every device object for the same ordinal.
sub _handle_for ($self, $device) {
    my $own = $self->_device;
    Carp::croak("The stream belongs to device " . $own->ordinal . ", not " . $device->ordinal)
        unless $own->ordinal == $device->ordinal;
    return $self->{handle};
}

sub _event_handle ($event, $device) {
    Carp::croak("Expected a CUDA::DriverAPI::Event") unless blessed $event && $event->isa('CUDA::DriverAPI::Event');
    return $event->_handle_for($device);
}

1;

__END__

=encoding utf-8

=head1 NAME

CUDA::DriverAPI::Stream - A queue of device work

=head1 SYNOPSIS

    my $stream = $dev->stream(priority => -1);

    $kernel->launch(%config, args => \@args, stream => $stream);

    $dev->with_stream($stream, sub {
        $step->(@args) for 1 .. 10;    # launched on $stream
        $buffer->fill(0);
    });

    my $done = $stream->record;        # a CUDA::DriverAPI::Event
    $other->wait_for($done);
    $stream->synchronize;

=head1 DESCRIPTION

Returned by L<CUDA::DriverAPI::Device/stream>. Work queued on one stream runs
in order; work on different streams may overlap.

Unless created with C<< non_blocking => 1 >>, a stream synchronizes with the
legacy default stream that everything without a stream uses: work queued
there waits for earlier work on the stream and the other way around. So
reading a buffer without a stream still sees what kernels on the stream wrote
before. A non-blocking stream does not do this; order its work with events
or C<synchronize>.

=head1 METHODS

=over 4

=item C<< $stream->synchronize >>

Waits until all work queued on the stream has finished, and reports an error
raised by it.

=item C<< $stream->is_done >>

True if all work queued on the stream has finished.

=item C<< $stream->record($event) >>

Records C<$event> (a new L<CUDA::DriverAPI::Event> by default) at the current
end of the stream and returns it.

=item C<< $stream->wait_for($event) >>

Makes later work on the stream wait until C<$event> has completed, without
blocking Perl. Returns the stream.

=item C<< $stream->priority >>

=item C<< $stream->non_blocking >>

The options it was created with.

=item C<< $stream->device >>

The L<CUDA::DriverAPI::Device> it belongs to.

=item C<< $stream->release >>

Destroys the stream now; work already queued still completes. Returns false
if already released.

=back

=cut
