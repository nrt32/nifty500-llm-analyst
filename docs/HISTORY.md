# History

- 2026-12-31 - Paper ledger reset: removed all 43 trades (2026-W37 to W52). Each was logged while the Bear review was failing, and exits never ran, so they could not validate the strategy. Validation restarts from an empty ledger. Recover: `6954ea9:data/ledger/paper_ledger.csv`
