#!/usr/bin/env perl
# Checks that every driver function in CU_FUNCTIONS (lib/CUDA/DriverAPI.xs)
# exists in CUDA 12.0 and that its pointer type, taken from the prototype in
# cuda.h, is the ABI cuGetProcAddress returns when asked for version 12000.
# cudaTypedefs.h declares one PFN_<name>_v<version> per ABI; the newest one up
# to 12000 is the one the module gets.
#
#   perl author/check-driver-abi.pl [cuda-include-dir]
use v5.40;
use File::Temp ();

my $include = shift // find_include() // do {
    say 'no CUDA Toolkit found; skipped';
    exit 0;
};
my $typedefs = do {
    open my $fh, '<', "$include/cudaTypedefs.h" or die "$include/cudaTypedefs.h: $!\n";
    local $/;
    <$fh>;
};
my $xs = do {
    open my $fh, '<', 'lib/CUDA/DriverAPI.xs' or die "lib/CUDA/DriverAPI.xs: $!\n";
    local $/;
    <$fh>;
};

my ($list) = $xs =~ /#define CU_FUNCTIONS\(X\)(.*?)\n\n/s or die "CU_FUNCTIONS not found\n";
my @names = $list =~ /X\((\w+)\)/g;

my (@errors, @asserts);
for my $name (@names) {
    my @versions = sort { $a <=> $b } $typedefs =~ /\bPFN_\Q$name\E_v(\d+)\b/g;
    if (!@versions) {
        push @errors, "$name: no PFN_${name}_v* in cudaTypedefs.h";
        next;
    }
    my @usable = grep { $_ <= 12000 } @versions;
    if (!@usable) {
        push @errors, "$name: introduced in $versions[0], after CUDA 12.0; resolve it as optional with a typedef";
        next;
    }
    push @asserts, sprintf '_Static_assert(__builtin_types_compatible_p(__typeof__(&%s), PFN_%s_v%d), "%s");',
        $name, $name, $usable[-1], "$name: the cuda.h prototype is not the ABI of version 12000";
}

if (@asserts) {
    my $c = File::Temp->new(SUFFIX => '.c');
    print {$c} "#include <cuda.h>\n#include <cudaTypedefs.h>\n", map { "$_\n" } @asserts;
    close $c;
    system($ENV{CC} // 'cc', '-fsyntax-only', "-I$include", "$c") == 0
        or push @errors, 'a pointer type does not match its CUDA 12.0 ABI (see the compiler output above)';
}

say for @errors;
say scalar(@names) . ' driver functions checked' unless @errors;
exit(@errors ? 1 : 0);

sub find_include () {
    for my $home (grep { defined } $ENV{CUDA_HOME}, $ENV{CUDA_PATH}, '/usr/local/cuda', '/opt/cuda', '/usr') {
        return "$home/include" if -f "$home/include/cudaTypedefs.h";
    }
    return undef;
}
