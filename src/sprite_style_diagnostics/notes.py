"""

Corpus = a collection with shared provenance, like a texture pack.
- A pack is a good corpus label, but not proof that every asset expresses the same style.
Reference set = the particular examples supplied to judge a query.
Style mode = A potentially coherent subset of conventions within a corpus.

Reference set conditions:
- broad reference: diverse items from one pack.
    - "Does this fit the corpus generally?"
- content-conditioned reference: items from that pack sharing broad depiction requirements with query.
    - "Does this fit how this corpus treats comparable depiction problems?"

-----

# Two evaluation tasks.

Crossed-content corpus attribution (convenient weakly supervised development task):

    For an item I that is present in packs A and B, construct reference sets A[~I] and B[~I].

    Ask whether
    E(query = sprite of item I in pack A, reference set = A[~I])
    <
    E(query = sprite of item I in pack A, reference set = B[~I]).

Artist-rated compatibility (actual validation of intended critic):

    Given a reference set, candidate sprite A, candidate sprite B,

    Ask: which candidate is more compatible with the reference set's rendering conventions,
    ignoring object identity as much as possible?

    A, B, equally, or insufficient evidence.
    Optionally ask separate questions about boundary treatment, chromatic organization, and cluster organization.

A given model can succeed on A and fail on B. However, we will focus on A for now.

-----

# Hypotheses:

A sprite's rendering conventions are partly expressed
by how spatially adjacent color transitions organize into structures
as progressively stronger transitions are admitted.

Pixel positions are meaningful --> Preserve the native grid
Side and corner contacts differ --> Encode them separately
Local color difference approximates transition strength --> Order contrast-connectivity events
Small-transition paths can form coherent regions --> Use a connectivity hierarchy
Spatial color use matters beyond palette occupancy --> Keep colors attached to pixels
Pack membership is a useful weak label --> Run crossed-content attribution


------



"""