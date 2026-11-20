# MBresponse

[`lisa-response/`](lisa-response/) contains `gwresponse`: the LISA frequency-domain TDI response (A, E, T) as a [Jim](https://github.com/GW-JAX-Team/Jim) detector, analytic instrument noise, and joint LISA + ground-based likelihoods for parameter estimation with IMRPhenomD. See its [README](lisa-response/README.md) and [validation plan](lisa-response/VALIDATION.md).

```bash
git clone https://github.com/KarelPletsStriker/MBresponse.git
cd MBresponse
pip install -e "lisa-response[test,examples]"
pytest lisa-response/tests
```
