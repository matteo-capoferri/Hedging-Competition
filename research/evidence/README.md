# Evidenze della ricerca HedgingLab

Il primo commit conserva il working tree di de30255. I runner di ricerca, inclusi
emergency e cap2, si eseguono dalla root della worktree con gli input di training.

Le utility in research/legacy-output-tools conservano la struttura che avevano
sotto output. Per quelle che usano __file__, copiare il relativo sottoalbero nella
posizione output originaria in una worktree di ricerca separata. I sei script che
usavano una directory Temp personale usano ora la Temp fornita dal sistema.
I sorgenti originali e gli output sono nell'archivio locale.

Gli script in research/audit derivano dallo ZIP delle evidenze. Usarli con
HedgingLab_PCHIP_Audit.zip estratto, i moduli dell'evidenza nelle loro posizioni
originali e la configurazione Python/dati documentata dal pacchetto. Gli script
storici del checkout e quelli dell'audit appartengono a due riproduzioni distinte.
I tape di mercato e i dati ufficiali riservati vanno forniti separatamente.

Hedging_Research_Evidenze_Locali.zip ha SHA-256 dce4621947dad2095b4c6d22bd23934e944611ffbd40fc422e3b69da7329fefd.
outputs-sha256.json associa ciascun percorso logico al suo membro nell'archivio.
I contenuti identici condividono un membro. Ripristinare gli alias copiando il
membro alle rispettive destinazioni in una directory isolata. I file grezzi,
le cache e gli archivi non sono distribuiti con questo branch.
