# Report outline (final report)

Owner of each section in brackets. Put figures and screenshots in `report/figures/`.

1. **Introduction & problem** [Dheeraj]: volatile prices, no single best model, why a DSS
2. **DSS goal** [Dheeraj]: turn "which model should I use?" into a structured, criteria-based decision
3. **Architecture** [Dheeraj]: diagram: data → database → model base → evaluation engine + knowledge base → UI
4. **Data** [Murli]: source (Binance public archive, why not the proposal's sources), period, rows, cleaning, missing minutes
5. **Database** [Murli]: the 5 tables and why raw data, features and results are kept apart
6. **Model base** [Vivall]: the 4 models, settings, tuning, chronological split + gap, % change as the target
7. **Knowledge base** [Murli]: expert scores with reasons; rule table (id, condition, action, reason)
8. **Evaluation criteria** [Chandra]: table of all 16: how measured, unit, higher/lower is better
9. **Decision method** [Chandra]: min-max normalisation, weighted sum, profiles, (sensitivity)
10. **User interface** [Dheeraj]: walkthrough with screenshots
11. **Results** [Chandra]: raw table, ranking for each profile, which rules fired
12. **Discussion & limitations** [all]: direction accuracy close to 50%, one coin, one time period, one horizon, expert scores are subjective
13. **Conclusion & future work** [Dheeraj]
14. **References** [all]
15. **Group contributions** [all]: who did what (matches TASKS.md and git history)

Individual reflections are written separately by each member.
