# Plot groups, members and collections

An ordinary PoS2 **plot group** holds one or more **member** plots in one
file. Each member has its own plot ID. The members share the group ID,
collection number and memo stored in the file. Their indices start at zero.

In a generated group filename, `s03-m001-x00128` means strength 3,
collection 1 and 128 members. All those members belong to collection 1.
Their indices run from 0 through 127. Renaming the file leaves its header
and the identities of its members intact.

## Why two drives can both start at m001

Within a fill, files that share a group ID form a **group-ID family**. The
verbose plan calls these “identity families”. Each file in the family gets a
different collection. A member’s plot ID depends on the group ID, collection
and member index. Reusing both the group ID and collection in another ordinary
file would duplicate the member IDs wherever their indices overlap.

For example, consider a new fill starting at collection 1 with one destination
directory on each of two HDDs. A and B stand for different group IDs.

| Physical drive and destination directory | First file | Second file |
|---|---|---|
| HDD A, `/disk-a/plots` | Group ID A, collection 1 | Group ID A, collection 2 |
| HDD B, `/disk-b/plots` | Group ID B, collection 1 | Group ID B, collection 2 |

Each HDD can use `m001` because its family has a different group ID. A drive
can have several families as the planner uses up the collection slots in each.
Numbering follows the physical storage resource behind each destination
directory. If two directories share one HDD, their files take turns in its
sequence. An ordinary `plot` job gives every file its own group ID.
To coordinate separate runs, [reuse a named collection set](plot.md#coordinate-separate-plot-runs).

## What the harvester looks up

At each signage point the filter computes one target per group ID.
It compares that target with the low bits of each file’s collection index.
When a file passes, the reader checks all its members.

| Group IDs | Collection indices | Can both files pass at the same signage point? |
|---|---|---|
| Same | Different in the bits being checked | No. At most one can match. |
| Same | Equal in the bits being checked | Yes. They always pass together. |
| Different | Any | Yes. The two decisions are independent. |

There are 256 possible indices. At eight or more filter bits all 256
are distinct. At seven bits only 128 are distinct. For example, 0 and
128 both end in seven zero bits. A new fill uses the narrower of the two
modeled filters to decide how many files can safely share an ID.
Passing together means the harvester has both files to check for that
signage point. Reader threads and the drive determine when each read runs.

A larger group shares the cost of opening the file and reading its index
across more members, but each lookup takes more member processing.

## Reduce HDD activity

For a new k28 fill, start with the defaults. Each drive starts at collection
0. Files share a group ID and use consecutive collection numbers so the
drive can have long gaps between reads. Giving every file the same number
would require separate group IDs. As [Chia’s PoS2 FAQ](https://docs.chia.net/chia-blockchain/consensus/proof-of-space-2.0/new-proof-faq/)
explains, those files pass the filter independently and several can need
the drive at once. xchplot2 leaves the drive’s power settings alone.

For example, take one group ID and an eight-bit filter. A window selects
one of 16 sets of collection numbers. Collections 0–15 occupy one set.
Collections 0–31 occupy two, leaving 14 of 16 sets empty. With those
32 files the drive can therefore have **87.5% quiet windows**.
With all 256 collections in use, every window has work. A four-bit filter
reaches every collection in a window, even if the drive has only one file.
The useful layout depends on which filters the farm will encounter.

The [Chia filter](https://github.com/Chia-Network/chia-blockchain/blob/main/chia/types/blockchain_format/proof_of_space.py)
compares 16 signage points per window.
[Four consecutive windows share a challenge](https://github.com/Chia-Network/chia-blockchain/blob/main/chia/full_node/full_node_store.py).
At the default cadence that spans about ten minutes. The estimate counts
each such interval as entirely busy if it has any eligible file. It assumes
independent challenges and group IDs, and counts a start when a busy interval
follows a quiet run longer than the standby timer. A quiet window can be too
short for a drive to sleep. [Compare the farming policies](farm-layout.md#choose-a-farming-policy)

To reduce how often the drive is read, compare strength 2 with strength 3
before plotting. Up to the network's filter cap, each additional strength
level halves the expected number of eligible files. It also costs roughly
twice the plotting compute and can lengthen full-proof solving. It does
not make an individual file smaller or its lookup faster. See
[Chia's farming requirements](https://docs.chia.net/chia-blockchain/consensus/proof-of-space-2.0/new-proof-farming-requirements/)
and [measure your harvester](farm-layout.md#measure-lookups-on-the-harvester).

[Choose group sizes and collection order](farm-layout.md) · [Read the collection and member count from a file](plot.md#plot-indices-and-collections)
