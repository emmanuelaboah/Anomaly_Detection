# Categorical records

The supplied training and test files contain 800 and 200 whitespace-delimited records, respectively. The [attribute list](ids-attr.txt) specifies the order and accepted categories for 11 inputs and a final class label. The [reader](../project.py) checks each record against that schema.

The original project notes refer to KDD. The exact source release and preprocessing steps are undocumented. The results here describe only the supplied tables.

Feature-pattern grouping uses the ordered input columns alone. The [evaluation notes](../readme.md) describe both test protocols.
