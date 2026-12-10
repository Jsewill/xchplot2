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
sequence. A standalone `plot` job gives every file its own group ID,
so all its files can use the same collection.

## What the harvester looks up

The farming filter uses the group ID and collection to decide whether a file
is eligible for a challenge. Two files in one family can pass the same check
only if their collections agree in the bits the filter compares. Files with
different group IDs can pass together. When a file passes, the reader looks
up all its members.
A larger group shares the cost of opening the file and reading its index
across more members, but each lookup takes more member processing.

[Choose group sizes and collection order](farm-layout.md) · [Read the collection and member count from a file](plot.md#plot-indices-and-collections)
