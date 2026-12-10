# Cellulose-prediction

**Ionic Liquid Solvent Parameter Prediction System**

This system uses machine learning models to predict the Kamlet-Taft solvent parameters of an ionic liquid from the structures of its cation and anion and the temperature:

- **α (hydrogen-bond acidity)**: the solvent’s ability to donate a hydrogen bond  
- **β (hydrogen-bond basicity)**: the solvent’s ability to accept a hydrogen bond  
- **π* (polarity/polarizability)**: the solvent’s dipolarity and polarizability  

### How to use it

1. **Start the system**  
   In the project folder, run `python app.py`, then open `http://127.0.0.1:5000/` in your browser.

2. **Single Prediction**  
   Open the **Single Prediction** page.  
   Enter the cation SMILES and the anion SMILES, enter the temperature in °C (default is 20), and click **Predict Parameters**.  
   The results display the α, β, and π* values.  
   Click **Show Structure** to view a drawing of the molecule.  
   The **Common Molecular Examples** section at the bottom of the page lets you fill in an example with one click, such as the cation TMA⁺ (`C[N+](C)(C)C`) or the anion TFSI⁻ (`N(S(=O)(=O)C(F)(F)F)(S(=O)(=O)C(F)(F)F)`).

3. **Multiple Prediction**  
   Open the **Multiple Prediction** page.  
   Fill in up to five sets of cation, anion, and temperature, then click **Batch Predict Parameters**.  
   You can compare the results as a bar chart, a line chart, or a table.

4. **Case Analysis**  
   The **Case Analysis** page already shows predicted results and a comparison for five ionic liquids at 80 °C.
