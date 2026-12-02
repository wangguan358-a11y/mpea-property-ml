-- Table elements (element dictionary) for `prepare --source postgres`
-- (column order = mpeaml.elements.ELEMENT_DICT_SCHEMA).
-- COLLATE "C" sorts by code point, the same order as Python's sorted().
SELECT element,
       "Z",
       "group",
       "row",
       category,
       atomic_radius,
       electronegativity,
       melting_point,
       youngs_modulus,
       vec,
       source
FROM mpea.elements
ORDER BY element COLLATE "C";
