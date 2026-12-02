-- Normalized tables in schema mpea.
--
-- Applied only by `python -m mpeaml.load_db`, which drops and recreates the schema and
-- loads the tables and views.sql in a single transaction.
-- Placeholders in double braces are filled from the resolved config by mpeaml.db.sql_params
-- (vocabularies), so the config stays the single source of these values.
-- Column order matches mpeaml.normalize.TABLES and db/queries/read_*.sql.

DROP SCHEMA IF EXISTS mpea CASCADE;
CREATE SCHEMA mpea;

CREATE TABLE mpea.source_references (
    doi     text PRIMARY KEY,
    ref_id  text,
    year    integer,
    title   text
);

CREATE TABLE mpea.elements (
    element            text PRIMARY KEY,
    "Z"                integer NOT NULL UNIQUE CHECK ("Z" BETWEEN 1 AND 118),
    "group"            integer NOT NULL CHECK ("group" BETWEEN 1 AND 18),
    "row"              integer NOT NULL CHECK ("row" BETWEEN 1 AND 7),
    category           text NOT NULL CHECK (category IN ({{element_categories}})),
    atomic_radius      double precision CHECK (atomic_radius > 0),       -- angstrom
    electronegativity  double precision,                                 -- Pauling
    melting_point      double precision CHECK (melting_point > 0),       -- K
    youngs_modulus     double precision CHECK (youngs_modulus > 0),      -- GPa
    vec                integer,
    source             text NOT NULL
);

CREATE TABLE mpea.records (
    record_id           text PRIMARY KEY CHECK (record_id ~ '^r[0-9]{5,}$'),
    raw_row             integer NOT NULL UNIQUE CHECK (raw_row >= 1),
    formula             text,
    comp_key            text,
    system_key          text,
    composition_valid   boolean NOT NULL,
    composition_error   text,
    doi                 text NOT NULL REFERENCES mpea.source_references (doi),
    processing          text CHECK (processing IN ({{processing_vocab}})),
    test_type           text CHECK (test_type IN ({{test_type_vocab}})),
    test_temperature    double precision,                                -- degC
    hv                  double precision,
    ys                  double precision,
    uts                 double precision,
    elongation          double precision,
    e_exp               double precision,
    microstructure      text,
    phase_class         text,
    grain_size_um       double precision,
    density_exp         double precision,
    density_calc_src    double precision,
    e_calc_src          double precision,
    elongation_plastic  double precision,
    o_wppm              double precision,
    n_wppm              double precision,
    c_wppm              double precision,
    numeric_invalid     text,             -- ';'-joined columns whose raw value was not a finite number
    CONSTRAINT records_composition_state CHECK (
        (composition_valid AND comp_key IS NOT NULL AND system_key IS NOT NULL AND composition_error IS NULL)
        OR (NOT composition_valid AND comp_key IS NULL AND system_key IS NULL AND composition_error IS NOT NULL)
    )
);

CREATE INDEX records_comp_key_idx ON mpea.records (comp_key);
CREATE INDEX records_doi_idx ON mpea.records (doi);

CREATE TABLE mpea.record_elements (
    record_id   text NOT NULL REFERENCES mpea.records (record_id),
    element     text NOT NULL REFERENCES mpea.elements (element),
    -- NaN compares greater than every number in PostgreSQL, so the upper bound also rejects NaN.
    amount_raw  double precision NOT NULL CHECK (amount_raw > 0 AND amount_raw < 'Infinity'),
    fraction    double precision NOT NULL CHECK (fraction > 0 AND fraction <= 1),
    PRIMARY KEY (record_id, element)
);
