-- Reference (dimension) tables for the analytics layer.
-- Executed with search_path set to "<analytics schema>, <source schema>"
-- (analytics, raw by default); objects are created in the first schema.
-- Idempotent: tables are recreated and repopulated on every build.

-- ---------------------------------------------------------------------------
-- dim_state: US state / DC with US Census Bureau region and division.
-- ---------------------------------------------------------------------------
DROP TABLE IF EXISTS dim_state CASCADE;
CREATE TABLE dim_state (
    state_code       CHAR(2) PRIMARY KEY,
    state_name       TEXT NOT NULL,
    census_region    TEXT NOT NULL,
    census_division  TEXT NOT NULL
);
INSERT INTO dim_state (state_code, state_name, census_region, census_division) VALUES
    ('CT', 'Connecticut',          'Northeast', 'New England'),
    ('ME', 'Maine',                'Northeast', 'New England'),
    ('MA', 'Massachusetts',        'Northeast', 'New England'),
    ('NH', 'New Hampshire',        'Northeast', 'New England'),
    ('RI', 'Rhode Island',         'Northeast', 'New England'),
    ('VT', 'Vermont',              'Northeast', 'New England'),
    ('NJ', 'New Jersey',           'Northeast', 'Middle Atlantic'),
    ('NY', 'New York',             'Northeast', 'Middle Atlantic'),
    ('PA', 'Pennsylvania',         'Northeast', 'Middle Atlantic'),
    ('IL', 'Illinois',             'Midwest',   'East North Central'),
    ('IN', 'Indiana',              'Midwest',   'East North Central'),
    ('MI', 'Michigan',             'Midwest',   'East North Central'),
    ('OH', 'Ohio',                 'Midwest',   'East North Central'),
    ('WI', 'Wisconsin',            'Midwest',   'East North Central'),
    ('IA', 'Iowa',                 'Midwest',   'West North Central'),
    ('KS', 'Kansas',               'Midwest',   'West North Central'),
    ('MN', 'Minnesota',            'Midwest',   'West North Central'),
    ('MO', 'Missouri',             'Midwest',   'West North Central'),
    ('NE', 'Nebraska',             'Midwest',   'West North Central'),
    ('ND', 'North Dakota',         'Midwest',   'West North Central'),
    ('SD', 'South Dakota',         'Midwest',   'West North Central'),
    ('DE', 'Delaware',             'South',     'South Atlantic'),
    ('DC', 'District of Columbia', 'South',     'South Atlantic'),
    ('FL', 'Florida',              'South',     'South Atlantic'),
    ('GA', 'Georgia',              'South',     'South Atlantic'),
    ('MD', 'Maryland',             'South',     'South Atlantic'),
    ('NC', 'North Carolina',       'South',     'South Atlantic'),
    ('SC', 'South Carolina',       'South',     'South Atlantic'),
    ('VA', 'Virginia',             'South',     'South Atlantic'),
    ('WV', 'West Virginia',        'South',     'South Atlantic'),
    ('AL', 'Alabama',              'South',     'East South Central'),
    ('KY', 'Kentucky',             'South',     'East South Central'),
    ('MS', 'Mississippi',          'South',     'East South Central'),
    ('TN', 'Tennessee',            'South',     'East South Central'),
    ('AR', 'Arkansas',             'South',     'West South Central'),
    ('LA', 'Louisiana',            'South',     'West South Central'),
    ('OK', 'Oklahoma',             'South',     'West South Central'),
    ('TX', 'Texas',                'South',     'West South Central'),
    ('AZ', 'Arizona',              'West',      'Mountain'),
    ('CO', 'Colorado',             'West',      'Mountain'),
    ('ID', 'Idaho',                'West',      'Mountain'),
    ('MT', 'Montana',              'West',      'Mountain'),
    ('NV', 'Nevada',               'West',      'Mountain'),
    ('NM', 'New Mexico',           'West',      'Mountain'),
    ('UT', 'Utah',                 'West',      'Mountain'),
    ('WY', 'Wyoming',              'West',      'Mountain'),
    ('AK', 'Alaska',               'West',      'Pacific'),
    ('CA', 'California',           'West',      'Pacific'),
    ('HI', 'Hawaii',               'West',      'Pacific'),
    ('OR', 'Oregon',               'West',      'Pacific'),
    ('WA', 'Washington',           'West',      'Pacific');
COMMENT ON TABLE dim_state IS 'US states and DC with US Census Bureau region and division.';

-- ---------------------------------------------------------------------------
-- dim_purpose: readable labels and a coarser grouping for loan purpose.
-- ---------------------------------------------------------------------------
DROP TABLE IF EXISTS dim_purpose CASCADE;
CREATE TABLE dim_purpose (
    purpose        TEXT PRIMARY KEY,
    purpose_label  TEXT NOT NULL,
    purpose_group  TEXT NOT NULL
);
INSERT INTO dim_purpose (purpose, purpose_label, purpose_group) VALUES
    ('debt_consolidation', 'Debt consolidation',      'Debt refinancing'),
    ('credit_card',        'Credit card refinancing', 'Debt refinancing'),
    ('home_improvement',   'Home improvement',        'Home'),
    ('house',              'Home purchase',           'Home'),
    ('moving',             'Moving',                  'Home'),
    ('renewable_energy',   'Renewable energy',        'Home'),
    ('major_purchase',     'Major purchase',          'Consumer purchase'),
    ('car',                'Car',                     'Consumer purchase'),
    ('vacation',           'Vacation',                'Consumer purchase'),
    ('wedding',            'Wedding',                 'Consumer purchase'),
    ('small_business',     'Small business',          'Business'),
    ('medical',            'Medical',                 'Medical and other'),
    ('educational',        'Educational',             'Medical and other'),
    ('other',              'Other',                   'Medical and other');
COMMENT ON TABLE dim_purpose IS 'Loan purpose labels and groups (all 14 values in the source).';

-- ---------------------------------------------------------------------------
-- dim_band: fixed segmentation bands, half-open [lower_bound, upper_bound).
-- upper_bound NULL = open-ended. Must match src/risklens/analytics/bands.py.
-- ---------------------------------------------------------------------------
DROP TABLE IF EXISTS dim_band CASCADE;
CREATE TABLE dim_band (
    band_type    TEXT    NOT NULL CHECK (band_type IN (
                     'income', 'dti', 'loan_amount',
                     'loan_to_income', 'revol_util', 'delinq_2yrs', 'predicted_pd')),
    band_order   INTEGER NOT NULL,
    band_label   TEXT    NOT NULL,
    lower_bound  NUMERIC NOT NULL,
    upper_bound  NUMERIC,
    PRIMARY KEY (band_type, band_order),
    CHECK (upper_bound IS NULL OR upper_bound > lower_bound)
);
INSERT INTO dim_band (band_type, band_order, band_label, lower_bound, upper_bound) VALUES
    ('income',      1, '<$30k',       0,      30000),
    ('income',      2, '$30k-50k',    30000,  50000),
    ('income',      3, '$50k-75k',    50000,  75000),
    ('income',      4, '$75k-100k',   75000,  100000),
    ('income',      5, '$100k-150k',  100000, 150000),
    ('income',      6, '$150k+',      150000, NULL),
    ('dti',         1, '0-5%',        0,  5),
    ('dti',         2, '5-10%',       5,  10),
    ('dti',         3, '10-15%',      10, 15),
    ('dti',         4, '15-20%',      15, 20),
    ('dti',         5, '20-25%',      20, 25),
    ('dti',         6, '25-30%',      25, 30),
    ('dti',         7, '30-35%',      30, 35),
    ('dti',         8, '35%+',        35, NULL),
    ('loan_amount', 1, '<$5k',        0,     5000),
    ('loan_amount', 2, '$5k-10k',     5000,  10000),
    ('loan_amount', 3, '$10k-15k',    10000, 15000),
    ('loan_amount', 4, '$15k-20k',    15000, 20000),
    ('loan_amount', 5, '$20k-25k',    20000, 25000),
    ('loan_amount', 6, '$25k-30k',    25000, 30000),
    ('loan_amount', 7, '$30k+',       30000, NULL),
    ('loan_to_income', 1, '0-10%',    0,  10),
    ('loan_to_income', 2, '10-20%',   10, 20),
    ('loan_to_income', 3, '20-30%',   20, 30),
    ('loan_to_income', 4, '30-40%',   30, 40),
    ('loan_to_income', 5, '40-50%',   40, 50),
    ('loan_to_income', 6, '50%+',     50, NULL),
    ('revol_util',  1, '0-20%',       0,  20),
    ('revol_util',  2, '20-40%',      20, 40),
    ('revol_util',  3, '40-60%',      40, 60),
    ('revol_util',  4, '60-80%',      60, 80),
    ('revol_util',  5, '80%+',        80, NULL),
    ('delinq_2yrs', 1, 'None',        0, 1),
    ('delinq_2yrs', 2, '1',           1, 2),
    ('delinq_2yrs', 3, '2',           2, 3),
    ('delinq_2yrs', 4, '3+',          3, NULL),
    ('predicted_pd', 1, '0-5%',       0,  5),
    ('predicted_pd', 2, '5-10%',      5,  10),
    ('predicted_pd', 3, '10-15%',     10, 15),
    ('predicted_pd', 4, '15-20%',     15, 20),
    ('predicted_pd', 5, '20-25%',     20, 25),
    ('predicted_pd', 6, '25-30%',     25, 30),
    ('predicted_pd', 7, '30-40%',     30, 40),
    ('predicted_pd', 8, '40%+',       40, NULL);
COMMENT ON TABLE dim_band IS
    'Fixed segmentation bands (USD, percent or count; see bands.py); [lower, upper).';
