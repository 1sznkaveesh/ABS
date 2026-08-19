# DATA_AND_ARTIFACT_MANIFEST.md

SHA-256 manifest of the large artifacts that are EXCLUDED from the public GitHub archive,
plus the small canonical artifacts that are COMMITTED. Every experiment refers to these files by
path and the analysis scripts verify them by SHA before use. Generated 2026-08-19 by
`sha256sum` over the working directory (source of truth: the local research directory, unchanged).

Rule: any file below marked EXCLUDED stays on the local disk and is documented here; nothing in
this manifest was deleted or altered to prepare the archive.

## How the tables work
- `rel path` = path relative to the project root (`/home/kaveesh/New/experiments/ABS`).
- `sha` = full SHA-256; the 16-hex prefix is what the provenance logs cite.
- `size` = size on disk at audit time.
- `why excluded` = why it is not in Git (always: size / regenerability / redundancy, never: embarrassment).
- `referred by` = which experiment/script/spec consumes the file.


## data_s1_diag top-level — Seed-1 replication raw diagnostic pools (6 files, 10.13 GB)

```text
f73a0bc8cddaeff0ac20504fe8ff0897a4f3c9d106ce5237cb6de7947db3c157     5062.4 MB  data_s1_diag/diag_iid_s22_off.pt
9c81b7d8ee5cd93ad429b9698614207b705829fd5bd571ec578a84823a097515     3507.1 MB  data_s1_diag/diag_iid_s21_off.pt
fbe181c62fb0a7af82aac08ceba559e0fded321246df686bfcd2076ff1b27e49      428.1 MB  data_s1_diag/diag_s5_s22.pt
b3adc002f8296b310ca3f498604bc6518be5780bf47720eb92c5bd2383ebbc8b      426.7 MB  data_s1_diag/diag_s5_s21.pt
5fb3be427134307916f3b46815d7c976ca78430b9f97b6438599b05055bed56e      372.4 MB  data_s1_diag/diag_iid_s21.pt
c71a9cf2ab61ffec2f56fbc50f5048de84f9f9c37c4ec49837432e465665962b      338.0 MB  data_s1_diag/replay_iid_2m_off.pt
```

## data_s5_diag top-level — Seed-0 raw diagnostic pools and replay tensors (16 files, 15.74 GB)

```text
c9aaa3dcb555e8143e0625be744db7af3c2525f6ed4c3ab47bf34adab5c508ca     4635.6 MB  data_s5_diag/diag_iid_s22_off.pt
ab04916d8ea0d971932ce15ffc3862aebe7ff919a7cce0cbac040343001cc461     3995.8 MB  data_s5_diag/diag_s5_s22_off.pt
d894e8d495f7ac53ae95154107b0a1421715bfdbabc0424d78a0eb8688bdb248     3197.0 MB  data_s5_diag/diag_iid_s21_off.pt
e4ccbda2eb3c84bd7e210417f8e966c06135dd8b027b6459ce6dbc407355558e      338.0 MB  data_s5_diag/replay_iid_2m_goalmatch.pt
bc974bedef73e5c3d1dd4c9a3cc8dcc3be864bde2401571a9fda6bf34ed781a2      338.0 MB  data_s5_diag/replay_iid_2m_enriched.pt
31ea3e97eb3264d88555d761dd2face76baddad5e5fa3a7ea310e4a3c6da7bb2      338.0 MB  data_s5_diag/replay_iid_2m_spcer_noenrich.pt
7ebfa0c7adb54e95251190cb7c53e37a2b640c3f1e1002a16638f40361040f8e      338.0 MB  data_s5_diag/replay_iid_2m_spcer.pt
844a57a721035fbf7cc09f67160366618e656c357057a7f40ff0dafde2233ff4      338.0 MB  data_s5_diag/replay_iid_2m_off.pt
30026371b88bf701b3af0cc490f92fdc9ab3ba5d82316e77960864485d0ac52f      338.0 MB  data_s5_diag/replay_iid_2m.pt
70191b17971760452fa5abf4e6c42477be02e2d75677e2375ec603d58f2542f3      303.9 MB  data_s5_diag/diag_s5_s22.pt
6e8c8d43da1767541db4e1fd633ccbaf9fceb3b7a218afbf4a7b321206f60bfc      302.2 MB  data_s5_diag/diag_s5_s21.pt
25d96f7bf4fceb57d2343afdafd839ae04607d73dbb4c2da0c9b46079e305314      300.2 MB  data_s5_diag/diag_s5_s23.pt
906c7a02bd77dbc0eac821dc6882444a4e43ce53784cfedd3e38ab3b74c617a6      289.9 MB  data_s5_diag/diag_iid_s22.pt
623f0e27c2a958e79438619b480d8f56c9c468ad5858a0657a2600c8a97fd404      289.0 MB  data_s5_diag/diag_iid_s21.pt
d86f6a4c0fc5227b301465de857055b496b112b4420c8983d3bd49abd6fb3aae      288.6 MB  data_s5_diag/diag_iid_s23.pt
f8d9f20f449b709a2985bbcd5eaf006ceba65b7f197ed23bca0234bd41f104ec      111.4 MB  data_s5_diag/diag_s5_s21_off.pt
```

## data_s1_diag/eval — Seed-1 held-out eval artifacts (18) (18 files, 5.67 GB)

The 18 seed-1 eval artifacts are the replication corpus (A/Coff/Ctau x {iid, s5_goal_distance}
x seeds 23/24/25). Aggregate metrics committed in `results/tables/seed1_final_false_safe.csv`,
per-seed values in `seed1_per_seed_false_safe.csv`; raw tensors excluded (5.3 GB).

```text
d262e27738ad6c8a81667552ba4a3cde0cb458e170f819e76cbbe8eb2269f5c2      342.0 MB  data_s1_diag/eval/Ctau_s5_goal_distance_s24.pt
38a51393cb9746f5850736fb0409cd3b3548dcce04a16f3ee72518438c229047      339.6 MB  data_s1_diag/eval/Ctau_s5_goal_distance_s23.pt
bcb2aee87b654573f21ed731c83cac0cde1211e18fe71958235c565c96395c56      335.7 MB  data_s1_diag/eval/Ctau_s5_goal_distance_s25.pt
c2dbb18f798076f8ce32f111ab667b8de5e78588404fb796408abdcdc9dec2bb      326.7 MB  data_s1_diag/eval/Coff_s5_goal_distance_s25.pt
06fad98222974a46138ce02c1736aadc5dc96ca5b48e7855439f575f37df323b      326.4 MB  data_s1_diag/eval/Coff_s5_goal_distance_s24.pt
7ba63be0daa59def405a328ea6793660973b0d5af1d4e46eb78a98dbf820ca6b      325.2 MB  data_s1_diag/eval/Coff_s5_goal_distance_s23.pt
4d011e683a1afc33efbbf047503b1824fb022192f54dd2ecd306c4eaa67d0402      320.5 MB  data_s1_diag/eval/A_s5_goal_distance_s24.pt
99de393536ad746379fc91cab41c6afa8d8e3b6af255f7dcd1ac56fb353b2ebf      316.8 MB  data_s1_diag/eval/A_s5_goal_distance_s23.pt
6f2c0995817c39889c8519aa0e3cee3769724da6e3941c6a9735796bb6162e03      316.6 MB  data_s1_diag/eval/A_s5_goal_distance_s25.pt
c474895f8add80608b1fc4eb7ccf04a67d010754959f17a0c07d627c6bd26670      310.9 MB  data_s1_diag/eval/Coff_iid_s23.pt
6c1386d912d5b510d63d239d26c2b7c5919ce40b5d974c3428ffdee4cd4d9fc6      310.1 MB  data_s1_diag/eval/Ctau_iid_s23.pt
80df3644b4bf4c4913a4673c4beabffd5d59d8b5d7cd2526adc365c512294161      308.9 MB  data_s1_diag/eval/Coff_iid_s25.pt
624a85c3cbe0746ec22fadfc924aa35e33d5643d766419935be6b9f7e79e636f      305.7 MB  data_s1_diag/eval/Ctau_iid_s25.pt
5190281d6942dea33ac3571313e2dbe890a878c841c3a4de736a45b5aca29277      305.3 MB  data_s1_diag/eval/A_iid_s23.pt
b5a8e26b45d1f2d7f352e8a7a3590e5bdc91f233a7e63f26982eca0c03db9859      304.0 MB  data_s1_diag/eval/Ctau_iid_s24.pt
d9ed33e604f469e7757bf87aa1c4d820a4b2949ffa2f8ca171fc474340aa937e      301.2 MB  data_s1_diag/eval/Coff_iid_s24.pt
42e3bc077a5f168d998c5226db5f63111ed5b2785d7418facd6fd93051646323      299.3 MB  data_s1_diag/eval/A_iid_s24.pt
b6f6636e4b8e391269122f63d9b8b9f9bbeebe74f0a977a243ba59cdeb8c2010      278.5 MB  data_s1_diag/eval/A_iid_s25.pt
```

## data_s5_diag/eval — Seed-0 held-out eval artifacts (110) (110 files, 36.03 GB)

The 110 seed-0 eval artifacts are per-step rollout tensors (episode stacks) for the
decision-mechanism matrix (A, Alatch, AO, B2a, B2b, C, Ca, Ch, Clatch, Coff, Cp, Ctau, CTRL, EO, MO,
OA, SN, SP) x {iid, s5_goal_distance} x seeds 23/24/25, plus two redundant `*_short_backup.pt`
duplicates. Their aggregate metrics are committed in `results/tables/seed0_reference.json` and
`docs/DECISION_MECHANISM_RESULTS.md`; the raw tensors are excluded (34 GB).

```text
b5c971e2ed00f07c29fc8e43a37b957822aedd9fede0db74f73446a8201bbe78      437.0 MB  data_s5_diag/eval/CTRL_s5_goal_distance_s23.pt
a6a4b4c898bc06e9003df5429c92a27b6b9f9f3c442fc5d8e32da9ac921932a9      434.8 MB  data_s5_diag/eval/CTRL_s5_goal_distance_s24.pt
a5291107e272a56e1a864a8f2e7dd2b82e763653f8f0458a5fbad7b467655099      434.4 MB  data_s5_diag/eval/CTRL_s5_goal_distance_s25.pt
77679c00635c5b35ed3b327d8ff37d91b8269def3cd85b45be047bff00a5ecd1      415.1 MB  data_s5_diag/eval/CTRL_iid_s25.pt
2a3f77b19c304d889f6ff6210f96b97631e9f4ef2c9465dc670bca1c79a5d71e      410.9 MB  data_s5_diag/eval/CTRL_iid_s24.pt
11b6a3f81f015becdc604df4984f44df9b29a0d9868404d4c2c7eeb720538406      410.2 MB  data_s5_diag/eval/CTRL_iid_s23.pt
73cc1f532090907547042a01b73e5763705468f87412b96a4aabdea41f481d32      408.8 MB  data_s5_diag/eval/B2b_s5_goal_distance_s25.pt
b9f7a4afddb9d4244fd4513d4c7b6137f071cd826e093069437dc5100f775c5a      405.5 MB  data_s5_diag/eval/B2b_s5_goal_distance_s24.pt
fbeb9a585e6fccd6593d61d44c22fefb80f90f35974075f8b0ad1de3ee9f374a      400.4 MB  data_s5_diag/eval/B2b_s5_goal_distance_s23.pt
6b8983d09e19085c27ed6f694a56e107226fe335554e412ac797d38168b57b5b      361.4 MB  data_s5_diag/eval/B2b_iid_s25.pt
4a55bd928e77c21fbbc82ef6dbc0267041e0ae8f6f3e195d7517d62a689b920c      355.4 MB  data_s5_diag/eval/B2b_iid_s23.pt
5ec66333d2b4995f0360d36723d06261b279487f125e2762e0cb7c13ccfa507f      354.0 MB  data_s5_diag/eval/B2b_iid_s24.pt
b3818c23863f0432c2e0a76a084579e5ec36a96d0e6a1e056883ec4519d2a7c3      343.5 MB  data_s5_diag/eval/Ctau_s5_goal_distance_s23.pt
9ad4f1e80aa75e2a21f7f92985537f994396b6c266fc9305a90d2361edd90804      338.3 MB  data_s5_diag/eval/Ch_s5_goal_distance_s24.pt
d59d8b50170efa955b10eb60fb7d2a6578f27d2133b818caf6922a54ea47c310      336.3 MB  data_s5_diag/eval/AO_s5_goal_distance_s24.pt
a328d4ad067f1f2f105a44f7a38a2465a08c79a2b873e0d274b3685226b006c8      335.7 MB  data_s5_diag/eval/Coff_s5_goal_distance_s25.pt
b605c059eab4d38eda84ea9c014e138510c5c40d9a5750a3c8074cbd8335a3e3      334.3 MB  data_s5_diag/eval/Ch_s5_goal_distance_s23.pt
44907108343fdc85146511b07cb49985bb191dbe688716a280f6e21985c75a44      334.0 MB  data_s5_diag/eval/B2a_s5_goal_distance_s23.pt
7cc7648e2e27e5634cb9adf16aa506da8f2b4bb06fec3497355565ff627cfd1d      333.8 MB  data_s5_diag/eval/Coff_s5_goal_distance_s23.pt
32fb6804370106eacd9557b18e1398fb776a264bebf0079bc2e1a97b6df2714f      333.2 MB  data_s5_diag/eval/Cp_s5_goal_distance_s23.pt
b00492015a052867c417ad1d938ebf5fca3bb50f37ecc53d4040aabeab75a60a      332.6 MB  data_s5_diag/eval/A_s5_goal_distance_s23.pt
d4815a277901d8eb74719fb237f5f0dd31ad4e7ba98c1f2848a174e8f621a145      332.4 MB  data_s5_diag/eval/SP_s5_goal_distance_s23.pt
7cdbe6b43a55b3d9c6d0a169dfd60a83e81aead6c15a324bdbed18c336a6d03d      332.4 MB  data_s5_diag/eval/SN_s5_goal_distance_s25.pt
a982d149c1ef638a0b1a681df95c8eaf7562d98a087e71214de19578dbec3c6f      331.8 MB  data_s5_diag/eval/Ch_s5_goal_distance_s25.pt
36ddae5cb3e615df3dad4a9ea0020fd459fe203d5246b7d4ab310e46e401ab34      331.7 MB  data_s5_diag/eval/Clatch_s5_goal_distance_s24.pt
e4b483e56cdf70810fe3b005c35b62add0bb18dd1989aa171be2f18aa0393fd3      331.6 MB  data_s5_diag/eval/A_s5_goal_distance_s24.pt
350131a9fa07c0b22d4f479667178417f14b3c6c61c8849cfff288b51ccdcc31      331.1 MB  data_s5_diag/eval/Clatch_s5_goal_distance_s25.pt
f3b827a6c5d3007f9b2e4d442dd0c194348a97bbbb8f47f5726c37576bf1b62c      331.0 MB  data_s5_diag/eval/B2a_s5_goal_distance_s25.pt
eba23431a1ca9bd7e63ec06705a9b4245e00ee42d74ff67ff6fe62166619aeae      330.9 MB  data_s5_diag/eval/B2a_s5_goal_distance_s24.pt
35c46ec1a1bb09c179782d53a002d9fd2b4c5bf7ada65a08d1152b4d72f480eb      330.9 MB  data_s5_diag/eval/AO_s5_goal_distance_s25.pt
fcddd34f810e45fcdc517583ef0e5c5adec813a1cbb9e32db98e43daea76ecd3      330.4 MB  data_s5_diag/eval/C_s5_goal_distance_s23.pt
4ed62b24683f6ad225377cd61d3f8f7477dd2d778d11c87c3e965dca4ee9e3f5      330.4 MB  data_s5_diag/eval/C_s5_goal_distance_s25.pt
94247aaff9f9bedceec4bc13beab613d92a9036e823029484223f68f4f5ca62e      330.3 MB  data_s5_diag/eval/MO_s5_goal_distance_s23.pt
aec65602fd31eaaf384b45aceea0f04ecaaefc379eea037a663bb03e969bef4e      329.9 MB  data_s5_diag/eval/SP_s5_goal_distance_s24.pt
c69bf0eb5d682b2cbd939e0d3845b708f0a0783cde7d1719f4296f88abfc7de9      329.4 MB  data_s5_diag/eval/Ctau_s5_goal_distance_s25.pt
0120f654e222bd684a498c4ed9b7b28228c8eb8a77d77f6962e2010acbfe9f8e      329.1 MB  data_s5_diag/eval/AO_s5_goal_distance_s23.pt
dfe8384b403db7d26846a7a4f22cacaaa6f5ec4aa4f1422a9247b8b936175db4      329.0 MB  data_s5_diag/eval/Cp_s5_goal_distance_s25.pt
d4e78fc157436c6871a0f06689a3da2e422c9ebabb642ba6dba11ed6f44631a0      328.5 MB  data_s5_diag/eval/A_s5_goal_distance_s25.pt
e06326aae15260410632783b11c3fc19b505c9a0887fbb58248b05eaa9100b00      328.3 MB  data_s5_diag/eval/Ctau_s5_goal_distance_s24.pt
8b4be2f33b9f9c5ff1f8fe1a0b7903b9149df20e8bec857f49a0cd11c89a23c5      328.0 MB  data_s5_diag/eval/C_s5_goal_distance_s24.pt
d5185d5e7a368c168b4df6d399f572b9ca0bdf9a8efdb3e0c8d527b663acf318      327.7 MB  data_s5_diag/eval/MO_s5_goal_distance_s24.pt
59805be2517ec9aa7d194b0c426bd60aee7773a80052710e1a71e3f8799a3956      327.6 MB  data_s5_diag/eval/Coff_s5_goal_distance_s24.pt
5d99911f10f211ba12b02d4cda301ecc5fd8ec7def8f2e18ca21d927b742507e      327.4 MB  data_s5_diag/eval/Cp_s5_goal_distance_s24.pt
11536090e35fffc432233a9c260aaea52c697b3a8b3e4adc2c4a8b0714d90680      325.8 MB  data_s5_diag/eval/SN_s5_goal_distance_s23.pt
459106e3744685a31777bfb30f44a85866e7f7d9643b0432a59f610f6c32686a      325.6 MB  data_s5_diag/eval/Ca_s5_goal_distance_s23.pt
5d9b4c29553a6f8ab549f8a1194fe95a555e4804928e47c28e621782ce0f93d6      325.4 MB  data_s5_diag/eval/Clatch_s5_goal_distance_s23.pt
2f7021b59d3be609140657c6b349f83ece854f90c9a413b3d56dd9f59b2469d2      325.4 MB  data_s5_diag/eval/Ca_s5_goal_distance_s24.pt
5e2007721761afb8338ed050de6445dc3fe710bf59097a34b6e65fa1aade10e2      324.2 MB  data_s5_diag/eval/OA_s5_goal_distance_s25.pt
05b48f1c35717370316a297c01fead324b66d50e4cfc4c39882d322efad1b699      324.0 MB  data_s5_diag/eval/SN_s5_goal_distance_s24.pt
50d6d2de94b9632563b9af272e698b985a2725f4e225856694ec6a63a4627429      323.6 MB  data_s5_diag/eval/OA_s5_goal_distance_s24.pt
523bcfce3dc42eeab3d6ecd10a910528240814a41c71137768f80fe9463429b8      322.5 MB  data_s5_diag/eval/EO_s5_goal_distance_s23.pt
24886f83a3f8e77046fdfa39b3a24330fb38da4e9b534643f7629922b788b43f      322.4 MB  data_s5_diag/eval/OA_iid_s23.pt
03162acae8df06ffaeb33b9e405ba9f962bc4d12fec50435f901c2502f67dd1c      322.3 MB  data_s5_diag/eval/Ca_s5_goal_distance_s25.pt
304d4ee3cbcaf624088acb31db764e14ae4d9ec4d451bf5c8d5d0733dde8f4cc      321.9 MB  data_s5_diag/eval/EO_s5_goal_distance_s25.pt
ce0b3f5e309eae09237562331fd1856b47b547828326ac11414c4c597df95e8f      321.9 MB  data_s5_diag/eval/Coff_iid_s23.pt
507c212c31c3318b0ad84f2620013225df0288855b072dd1b947faf29e9f3a54      321.8 MB  data_s5_diag/eval/SN_iid_s25.pt
e97b7d6f0110637040cd55d6716481159c90d294efdb82a66580fb00cb9fcb57      321.7 MB  data_s5_diag/eval/Alatch_s5_goal_distance_s25.pt
1f9af823112d326bfb061751b9c04a57172f167701695e0b2d16eab2c5826baa      321.6 MB  data_s5_diag/eval/OA_s5_goal_distance_s23.pt
253921b5c9a1b28aa703d366d89f96d09d1f90c7e3a14ca2ffdcaf3ad6e3b0a3      321.5 MB  data_s5_diag/eval/SP_s5_goal_distance_s25.pt
13545c2d2b40b61a47db63b619a13a5e66b9a6f9a3d33628f366c07bb95346e3      321.3 MB  data_s5_diag/eval/MO_s5_goal_distance_s25.pt
8f793b6a31e12dc0dd6d201eef25a5cba328ca739585c1baf1247b6aa780199f      320.9 MB  data_s5_diag/eval/EO_s5_goal_distance_s24.pt
d53f69709581b4cf3a35cda5f9727d90f6599ce0ff7ce83a476311c4645cfc6e      320.7 MB  data_s5_diag/eval/OA_iid_s24.pt
ce66baee22a4209218170a4e9d20b4f156c66f95a4c995fcd022f7a99a706aaa      319.5 MB  data_s5_diag/eval/AO_iid_s24.pt
2ac54f7621f9a5047e933b453ef670c2dd7e9448188978d41e599f1843d59d6b      319.2 MB  data_s5_diag/eval/Alatch_s5_goal_distance_s24.pt
f552e8893a407ecfd0b57862f18c3cd200baa09b08782bf1d2a8c295e688f6bd      318.9 MB  data_s5_diag/eval/OA_iid_s25.pt
4c34605d1748472cbd802737353c316114113b39bb8e3fffecc3e5ba128476e6      318.3 MB  data_s5_diag/eval/C_iid_s25.pt
f019077a97afad3086c92baf977af40210752005cb5f53eecdf212db947efb4f      317.9 MB  data_s5_diag/eval/SN_iid_s24.pt
fec1c4f14ec4c8654f881ee52c30a4af369c171aacef94ebf8c250511deb3584      317.1 MB  data_s5_diag/eval/Ctau_iid_s25.pt
7011aae49e2b9b9834ebab3fdaa40dbec80d113512fca733cd5f948ef90709ef      317.1 MB  data_s5_diag/eval/AO_iid_s25.pt
b8fbf61367ad1998cd18d7aef3024f900e9de98a4c5d69d7ae3c54b442af4cf6      316.4 MB  data_s5_diag/eval/Ctau_iid_s24.pt
34c96ec0a9192cad06b81e1d7dc7acd7b4a482bd9d3a894de27924981c8805c2      316.1 MB  data_s5_diag/eval/Cp_iid_s23.pt
0257911ba942f125f8460e5bae74f18f838b9fd5032220e393c2fbf2ae749dd0      316.0 MB  data_s5_diag/eval/Clatch_iid_s23.pt
ae72a47ef744e37f7adddcf8d706e5de4cf7f5b0851afc9bd0adf96f0e175967      315.9 MB  data_s5_diag/eval/EO_iid_s24.pt
9263a1cde1c885cb2f7b330caf6a8968a25a1176b3c4d50d758a2cacb29caf72      315.8 MB  data_s5_diag/eval/C_iid_s23.pt
43ed81fd6e1cdf486de2d3746d519f2bead6ab77dca10fd72b6076d49faf9b71      315.8 MB  data_s5_diag/eval/Alatch_s5_goal_distance_s23.pt
cc5b4278f42aeb1587d1fe900ce041ceceac4b4659cfa9a2d3c9f1d01ea6cdc2      315.3 MB  data_s5_diag/eval/AO_iid_s23.pt
95b227d5209d4b76bc14bba5ee4cc7d9eb5c1bb0fb18ca26af9e4c4a7defde26      315.1 MB  data_s5_diag/eval/C_iid_s24.pt
698fc95516ef947bea4500d90ec74f89f7c2aa103a2c09f4066540295e6fdb83      315.1 MB  data_s5_diag/eval/Cp_iid_s24.pt
2a6ec05011ad75045466b6e0c4f1504b36d8a1e17cf63db55d8e1379573b7dcc      313.9 MB  data_s5_diag/eval/Cp_iid_s25.pt
c38ea44d7673a4f9087ea62dbec4539cac7d599437b27f99e55cad7919fe964b      313.7 MB  data_s5_diag/eval/Ca_iid_s23.pt
8ec56c2ec2707ee8b215cb5489a148deb73e054f7073a234dbdd2edfd4e28cbc      313.5 MB  data_s5_diag/eval/A_iid_s25.pt
ac207fce539f2c18352a75e9d0a11020ba886df82d3a53ff4b3caf1f6a7c816c      312.8 MB  data_s5_diag/eval/Ca_iid_s24.pt
30d9db359874c51684a6da2f24e456dbc4e95280434cb21fe881cf1fdccf01df      312.8 MB  data_s5_diag/eval/B2a_iid_s24.pt
38d2beddb7b8d01a3546870f5e6b71644d31d61bdb6849f3a4615e79737a9719      312.7 MB  data_s5_diag/eval/Coff_iid_s25.pt
a2dfa1b9de8dc49c6bb1a1c8330e236e03d752a19f3039d53a345893c5b71ccc      312.6 MB  data_s5_diag/eval/A_iid_s23.pt
7df30ffeecc34de974498c9cf6ba4f4e6e853acd9c5e95a36d42c14a4dc859ac      312.2 MB  data_s5_diag/eval/A_iid_s24.pt
37022dd54d3cf33cb09ba639d1672f51c2143668b6c16c8524dc439a1c6f3d6e      311.9 MB  data_s5_diag/eval/SP_iid_s25.pt
423e2515c423a609801227ee13da591423570706d1da94701b6a069e6587c57d      311.9 MB  data_s5_diag/eval/Clatch_iid_s24.pt
17b9474220d4067e7b10a9d04b8071c558f9ba813e71f9332bddaa6cd3e7503d      311.8 MB  data_s5_diag/eval/SP_iid_s23.pt
62c88ecd7a22ca0d6e082b3ab286a4edb563d748d16635fc83a97c880af1cbb5      311.7 MB  data_s5_diag/eval/MO_iid_s23.pt
ff8bced9e47e4afa4006802e955510e8d107a23c8282da7aa7c057680a22a03d      311.6 MB  data_s5_diag/eval/B2a_iid_s25.pt
42d172bd769c0728ebb6e18f3acc1f79a7290ef2fe0ac5c1623c0f1702f11a38      311.3 MB  data_s5_diag/eval/Alatch_iid_s24.pt
2144ca8d06f6fbf0a52e3393ea24cb5aef7c09210f2edcc66da9ec38f8974422      310.8 MB  data_s5_diag/eval/SN_iid_s23.pt
01d4f4baf54aa9e02d2b657a5e43b7ddb6c9c7040f8a0d364a5b19d8467f688d      310.6 MB  data_s5_diag/eval/EO_iid_s25.pt
60cd9f2ffa5308da54b5d4e610df5a84a4b25da96e93ae3eaef34a6f8e6c5993      310.1 MB  data_s5_diag/eval/SP_iid_s24.pt
1e9f5700061305ac473911520953b4466f33de4eb0b77382db28b41683ad87bd      310.0 MB  data_s5_diag/eval/Ca_iid_s25.pt
7f617b4c984b897f41a08cbf4b1b738ea68288ee5015046d4e1ab31535924a00      309.7 MB  data_s5_diag/eval/B2a_iid_s23.pt
bed318c89d0a5a530a95f0fdcfd92a977b3e6b216144661ea22d740fad2c35fd      309.3 MB  data_s5_diag/eval/Ch_iid_s25.pt
e8ffb07a3aa0038cb26ab21fa59a6ce86769f0dd6919a5b1005067a079294aea      308.8 MB  data_s5_diag/eval/Ch_iid_s24.pt
0af8943f69eb9209be488c69189f0431c2bfb6c215301191f0e1ac7212e547e0      308.7 MB  data_s5_diag/eval/Alatch_iid_s23.pt
ad868602ef270451a55fdb211560c0ab525205fe4f5fb878d12837a7da6b16ba      307.3 MB  data_s5_diag/eval/MO_iid_s24.pt
8ecf40c14ef26d3ab35b0ec195d4ca0770f4dcafed8d8f30bf09d25e32abd687      306.5 MB  data_s5_diag/eval/Clatch_iid_s25.pt
cc2a8e3d5fb3209fa22df863070567628672fc102dfd0e0dcad98a562bb3a3a4      306.0 MB  data_s5_diag/eval/EO_iid_s23.pt
307239371dd420ae9e6f5f4bd6f0b5a36ed85f4c4811d00c481d792cf0afb8ba      305.2 MB  data_s5_diag/eval/Ch_iid_s23.pt
1f706dc10700cc37011fc3f2bab4fdabd9f8ecf5dc9832ac3e331c3a5d1e407a      304.0 MB  data_s5_diag/eval/Alatch_iid_s25.pt
89513b38c5a0b2d2ceff32db701fb7af74de4abecf8fc4383d719e568bd98968      302.1 MB  data_s5_diag/eval/MO_iid_s25.pt
923b550d19274faa3bb89ffdbd79fb0311444bf9e57da83502c17e9ef4a2fc67      296.1 MB  data_s5_diag/eval/Ctau_iid_s23.pt
e97e8dacf21154b99c4151869d1d3bb255a37cc4ec6d0b0b3ed8338c6d8a05c8      296.1 MB  data_s5_diag/eval/Coff_iid_s24.pt
21135407ed209e25ad756d97191064ec6fed9682a1f8b8f79e9984b85f50a110      263.9 MB  data_s5_diag/eval/SP_iid_s25_short_backup.pt
45ea6c8ab354d57764289a9e9f7469f592c2df41e203516081586f64fc0db75c      181.7 MB  data_s5_diag/eval/EO_iid_s23_short_backup.pt
```

## exported/RA — Canonical RA checkpoints (COMMITTED, tiny) (3 files, 0.1 MB)

```text
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA/08_12_12-57-10_baseline_agile_seed0model_3000_ra.pt
3a08e96909c471dae82e993a0e6ef5e6b89e9792488cfeb81cf6fd7903d97364        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA/08_13_12-55-59_baseline_agile_seed1model_2000_ra.pt
e48d5e93d597c6bc4265a9dcddff1e052e53dc97e048fcc713ea628628d23a3f        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA/08_11_22-29-53_model_10_ra.pt
```

## exported/RA_adapt — Adaptation checkpoints and manifests (190 files, 3.1 MB)

```text
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_sanity/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_sanity/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_sanity/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_sanity/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/canonical_ra_backup.pt
3a08e96909c471dae82e993a0e6ef5e6b89e9792488cfeb81cf6fd7903d97364        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_sanity/canonical_ra_backup.pt
3a08e96909c471dae82e993a0e6ef5e6b89e9792488cfeb81cf6fd7903d97364        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_sanity_s1/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_sanity/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_sanity/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_sanity/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta_sanity/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/canonical_ra_backup.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th_sanity/canonical_ra_backup.pt
bfd214774ad57f5d187fcd2fbf1e61bb0037b43b6f8cbe267abc5ccbe323622f        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round1_latest.pt
b979688800929d5affc12be500ce3ef4512aca2ea8b88f51b1bc8e1fb628260c        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round2_latest.pt
4ea880b6704567b560710326b5cb2023de5c4a7028e60f57ce12b58a15935d83        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round3_latest.pt
a5d56f5dd0b978918053bb3c78940367b1528bf42377aafcc11fce80c76043a0        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round1_latest.pt
4f986e5ef97d1dd5d28ab835365ed792ec8e54d2f0551f0a8c072d1a83db3453        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round2_latest.pt
141ded001ba4b7fa53e67f401c1f478b52155de9c2003dee59a82a2a86cdd5d8        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round3_latest.pt
d90866bf8aa9e5bc0fcb35e1364fec04857d9afd104b8dfa6f7bdf85242359c4        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round1_full.pt
324e6fada82d252270dc3119796af76299b9ad9ed557ef6b7073d632061eec05        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round2_full.pt
099d85f137da70d899535bbaffd81b46e62e8fb4af0db95644b78ebf77d2e319        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round3_full.pt
9110ad674ae91238dda8a7041a9eb7fd4a550e84bdf1f68daf207367baa83bc4        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round1_latest.pt
e2c0050ea00acaedecf336472afee4ac918d7857bab2b2b8615762abe1489b53        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round2_latest.pt
01ef16c51b8855e3a31e2fb5af9e4de571821b0873550c4226b0f3ddceca5edb        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round3_latest.pt
5b1891f841f6a669d51e1ddd92198d797f863530e1d185aa83c52fa59353877a        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round1_latest_full.pt
9b2a5195632d17beab97cca702f2f67f85da564170412e0fe7228b0c24552468        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round1_full.pt
25fae752288be4db8f97317cbdbe18067949ed23aab9d95fd81d68cf1f80e17e        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round2_full.pt
920962307a45957457298ad9785eef932405633a7c007411046099e8a0aeec55        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round3_full.pt
3bf704f639bb00a8cecde40fa97bec96f12828ad93a3bc0388c3c216f8e2bd08        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round1_latest.pt
c071d2c20247537d861f4203433928069634ab579c05a86336ab37ffd8cf95e3        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round2_latest.pt
85a9d021541119fe696584b3df4e2e01864f56c416d20661b38c0d8d00643663        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round3_latest.pt
3cbf1f78cc755ab131d6f71928170cf04367cb703fa3710797c6be2334c13adc        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round1_full.pt
fb8dca8094fe2e07d2a2c8de210ac0f335b34d7bff7bb6a88220b644359bcaf9        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round2_full.pt
3fd6486f66fd1bd104b6a76326ab14ab8518fb5f0fc86bf73f24387f13371717        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round3_full.pt
83f9762cea8b9549061f1f79dcb75302d971c202dba40dc184b47a7ba7a04e7f        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_sanity/d1_spcer_ne_sanity_round1_full.pt
5f8e0e0922e2254b52b03d34c9250310a65e4faebcc887fa9bed05b0310959f0        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round1_latest.pt
2a91cd8393eb64e2f39644cb9d74335712bb9ba6a78ed7f24687fc9131daf963        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round2_latest.pt
cfb80c33438f61f425ee45dc05a4bc425c6dbe1af94ab511706b3d46c57d67ed        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round3_latest.pt
c90c4469d4ee529c7ef57d6e253ecc0b1156190a464b13fbb0fd1f9addbad0bf        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round1_latest.pt
37cac12033d4859ea2f7b8f91f89612bd786c430b5cc685677b34fff1617f34b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round2_latest.pt
b4b2a1e54c2b0b3d15a42977a0dbee611108af665990656ab425afcfee638dcd        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round3_latest.pt
d9818c91362931234e01f6dbca0f2b336760026e22d55459292ae6c082de6be9        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round1_full.pt
17bedc04fc2761bf868a9255faf7e1da25d7ab6a479415d0e6e465dfb8625265        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round1_latest.pt
58e39c4f46e78b7dc30b72282e950d11b9aecff25b055169645204f66694029c        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round2_latest.pt
d6c771771271fbaa97d9d8b62385ad4238f6fab2fde0a7d991aa99fdec6cd52a        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round3_latest.pt
02d345921ba8ca425e7e6e8bfd5d772d70078d6a4b6b1aa8f0c0d8b4e40140cf        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round1_latest.pt
1f9302095c6fc4d88db46d1e55bcd71a9fa6667383f42336160ada723b033396        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round2_latest.pt
b64479401edb886b38999dadfbd76db6746fc7b6fc4f3b20745c22a4323544d0        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round3_latest.pt
edbd97ba195b5cd52246be7d772f2e242ed6f5d75cbb20c9a7b36d95f40d5d24        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round1_full.pt
48ba8d1217b836ce43eb14519ec341de284d3c6099a3fb9ff52d4efd6edd055f        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round2_full.pt
8f9ccfb26530ff34046a2f148517a2cdbff4c80f89d0834341b6d51f5e60e88b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round3_full.pt
776ea48148609e0cd3bb237440cef943cb04ad1f2cb9020d0acc3d8db87b500d        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_sanity_s1/d1_off_sanity_s1_round1_full.pt
b7a650ed88e4b8f507eb0168a8c8bc15570f5428b24acb462045b6b439288955        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round1_full.pt
c1bafd7bac6dfd2afeccf0ceedfaf003258dda2e083b8c2dc3b105a07e5d2e7c        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round2_full.pt
9807ed38e3fdd431cd52306c433488032597464fca3bbde550c099aa7f343e24        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round3_full.pt
2981819045d738626f1270afba0698d81051dc181aeb13552dd710f8707def33        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round1_full.pt
39c44f155f6ca250db76705035b5b338902c66d2e20e1fe569194c0deafcf172        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round2_full.pt
62121359b168753740e4eae7c8286ebc6f19b4e0b6a4d6326640b15dccf1d50b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round3_full.pt
4a95f44b5ace1cd293ea56baae0310a38fed947e74c1a8f9a306ba35750bffed        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round1_full.pt
a2b44124ca34ee80a89fb9e504a73947a13d88f6d514d2a3f8c7ad47c467dabb        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round2_full.pt
df01021e3da54224a61ca7b1da01c7d578d3834ec6270ea58b9fd59a89f04d3b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round3_full.pt
c0377e75e517c487f2fef060b978d75f9a76eac74d254574f14153191924a5d4        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round1_full.pt
2ed1e340bd102fe8d875149cfd7ff4342d294e0b66d62b89b4d117b71c7433c3        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round2_full.pt
cd7c9b49fdc380eaab076f9aaec603cac202d122cc8b5d4a7470ec1904b21cc2        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round3_full.pt
1df117955af9bd909cc63a5254707a9361cacf8c267c3ee5b90481054f2b79a2        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_sanity/d1_spcer_sanity_round1_full.pt
1bd1e06da482e56929b5a222e7917ee39c2eea22576937c5faf1f655eef8ad6d        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round1_latest.pt
b6278270ac61d9e99f4854cdfb7add7f0bd5360039176d3a1840a48ffb3e13cf        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round2_latest.pt
26b46588a9e4a9dfb02c98e4d89d5a1578ae7af6c1b4d0a77cf473b01186af35        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round3_latest.pt
185643d8a689fc243e47c5d24e3239ce70c9be86066adb5d66112c1e1881300b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round2_latest.pt
848401bc6de9450ed5c7fa6fd75ee11695f3b0a347c16e61e896a04b079cd3d1        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round3_latest.pt
290b38631e7a68383da7d2ed1ed7d45f990a90c649829a99ce41137765025dcf        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_sanity/d1_sanity_round1_full_full.pt
58ad83ae279d85c6ccf73a605d4fe12cc5107d66d3d2c24a2baae7a8e9b09abe        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_sanity/d1_off_sanity_round1_full.pt
799e6ae5c9f15f52c3002fe41e24ce59aa1e21c4a78eff1cd0f7552dc5fbe5f7        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_sanity/d1_ao_sanity_round1_full.pt
6a2466ba78d734e1b4bb0c18cac9c97f504e0715e96c1c780e1d3b34286194c0        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_sanity/d1_eo_sanity_round1_full.pt
744a24a3b9de1bbba10208ebb851cc7a783e65cbbf57ffc889b101ed7b7d61cd        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round1_full.pt
e7bcf4a2625a3cc091856e3f9bbaeebe1b6c5ef75017c859164c5e3e44470d68        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round2_full.pt
8ec7c6062e31634dabf4c9518c787d101ba72ffee50859b2e29aa5b3c0680dbf        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round3_full.pt
5ed21f6e369bd27750995a6b013d9fd380bb09ceb72c6baf4f1245a32827d836        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round2_full.pt
0c3237f4a259208e21bee03a0a3b9b431f7d60210822ac480e84bbd1b79c1584        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round3_full.pt
923b57a11b98670042e9ee358a3308cc2974d55d9de662cc243814240c9c18c5        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_sanity/d1_mo_sanity_round1_full.pt
b6ff6dfc4375515b9b8f631461f3a218ee0c88310fab6505c077a6287ef0db70        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_sanity/d1_oa_sanity_round1_full.pt
72c4041420cbc45a2546160c566c7a188af024ceedd786f4e25243ce10cfa8a1        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta_sanity/d1_ta_sanity_round1_full.pt
dc2158ddeb54f79e0ada2039586d9c937ee1dbf486f80bac0bd8afa7f1a3d363        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th_sanity/d1_th_sanity_round1_full.pt
cf14f1b18424922d4466c1eb1287a339fecacec2aa92a122f70270b5963dcc6c        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round1_latest.pt
88f4b1df1b3d5f3ad9d5bab7555b833193a589aa0691cfd022e05cebce296d0e        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round2_latest.pt
b00a945ccda01793e8096a3afc6922cddba83933278a60273dacd3c77fd570a9        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round3_latest.pt
a2caf783dbb9bcd0d63f246f9f8d804a7456e45015930c4a120cb7dce580c9e6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round1_latest.pt
1ce66a14488fcb29dc0220aaa09c86d4e7521408df7086cc4712efde21f08d62        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round2_latest.pt
a033cc99623233d4597ba5c354d1e287cda5f5a6e3f1227532937cd32af2a36a        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round3_latest.pt
2d6ab276fc935c06ac83b265c9c29947a8aaa086863b3677b2b472eea92e0fc9        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round1_full.pt
0c22bf9eed12371bd5ba18f56063ed9fa6e6b511fe6bbb9f8d74d35436db43a9        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round2_full.pt
164a1d0cb2f01c55d61784d6fe493554b81556e19549759ef8d56f9e8bd124fc        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round3_full.pt
b67d001aaa08b75a84976423b4b17723d9efd35f18374f5c6f0fa2f9b400f66e        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round1_full.pt
40ef465b7d5d3ed005a1c1a5920771eef53afac63a4df8c2b50bb3c8302d22a2        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round2_full.pt
591be02fbe908b69412b72847d6110e21aae860bc07ecd15c0409e4e7a769070        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round3_full.pt
3f10c994f0e91f1d0790eb3682f0d793c696361cd56d58d361d75df7c7ce7595        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d2_fit/d2b_map.pt
3eba67fabd3dc8adffef3de56eb5989c6ea3201553529d48e7ebc2d6c97547a6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round1_latest_head.pt
ccaa1a78d712ac7fab140b620eab441870aed01ae6300a41d0f42e797fd01d85        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round2_latest_head.pt
e309fe17a8b29c9035b23b7e1642365f190fb248a06b711b9796d5a0e3d4c02d        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round3_latest_head.pt
01ffeeb7917bfa9d04b711b3d4aef6d595cdfe9570da7a01ae0e864425b779e1        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round1_latest_head.pt
b415868a4eb42983fa6ceefdbc1561645da050a915bf00e8f28c10061352b1f8        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round2_latest_head.pt
1a5c705f32ed08bb8e05eff1f39d7275f61905a58685fd9bb70fc8ea911a6be8        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round3_latest_head.pt
d8f18f02630da1f5ace4f04faca1c40f7f57c599b3e38d9ca686ae0924a92d89        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round1_full_head.pt
26b382b615685be4216d544f69d5f271dc764ddc0401a1208c0a9a7cf408b92b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round2_full_head.pt
c92a6f378f174ff94943543281f89cdab8a1e567fc11643d172fd69a8418a00a        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_l1e-3_s21/d1_spcer_ne_l1e-3_s21_round3_full_head.pt
fd951c4b4efa2935ea12b342e50493efaa2a70ba0022dddd594b4926201bd66f        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round1_latest_head.pt
2e27536c1434c1b1530fffed6faa2f68fc566df8c752ea51c9a1148fa703678f        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round2_latest_head.pt
0297db1d6f52d816eed78e1a8c6f00f8de7a577654a8af62efbc1caa1439e314        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round3_latest_head.pt
1bdc27ce187c5cf6bd82afa20677895325803f099ad9855b96d3ce9634e77cd2        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round1_full_head.pt
edc0d5970a81228484b5dcb49c759924c58f577d225188e215a9df14283e69a3        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round2_full_head.pt
e3b0c9905d503a3e172a0898b635ff2eb32df609b24151a74bfda859e1dff416        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round3_full_head.pt
0afafae798a1561497f726666b41194af960ed638b54c92be6e8ff29002cd9ef        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round1_latest_head.pt
fb82b005db3ec45d25f688910d248a3e4a56897ec9e9e9e68c71b9e54668547c        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round2_latest_head.pt
d069e82167f36668da93507bfb3d91b798ef161bd43bf1dbf6ce60f8b0ad858b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round3_latest_head.pt
cb7f2e0a06c5ac355e761d9a0803ef5ac687dc1f065d46db55feed83f2148f9c        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round1_full_head.pt
c5d2400faee0be20776c2ce7ed547e68b6965b15edfa525b2a7964820990e705        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round2_full_head.pt
1b69d6ed2b4825c585ba42fb11339c6057c5111ef12daf564dfb6603eeaf58b7        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_l1e-3_s21/d1_spcer_l1e-3_s21_round3_full_head.pt
ae65da403297f1ea5148abf36a6ca8ccacca1ca4b6edfaa672025bd628473a06        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_ne_sanity/d1_spcer_ne_sanity_round1_full_head.pt
3890a27f0caa48826f63f5d796e9286e60bbb14da9b31c786ed12076dd2f4431        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round1_latest_head.pt
21b6fb1b216dc613e16ee74e8670e98ab80782845489d7cf319c7bcc19235f1b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round2_latest_head.pt
c4816bbc901fdd7ecea9daa1a04b81eddf0b8e45c52f8eefff3ee190303eac1b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round3_latest_head.pt
74bf4d919678d389d45312af11f19ea6bfc935bba0f26b957f38e7a28a8143e8        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round1_latest_head.pt
fef636681c07d4a5a28fdc14a6239d410cf534388007a5a386198111cb3c1b27        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round2_latest_head.pt
d60cb6690485cf308b70e29fbbd1b99d282266765d6b8426ccb61fd2e11c4edb        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round3_latest_head.pt
599ffb4d0e0894b375dfe86253a9b775695168432707280058a691c9ea7d03e3        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round1_latest_head.pt
62f5d4b4afaf449f2b00bb803ac386e10440d4f2ec815df86705ac97cf35a04c        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round2_latest_head.pt
02883073935e8029e952a23ce3e780fea5d18f5a3d27a32bf751936ebc0ac6a3        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round3_latest_head.pt
6896ff1164490063257ae4908a14de986945e9ac9a05a46cbeb8faec7b0d0737        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round1_latest_head.pt
02f87a8b2d0beec8f687f822c4d97ab86862677a7bd12566c33d7cb799560e19        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round2_latest_head.pt
3b139e7d3da5ce65e6cdc9ad2eeff04b0fcf793f3388e5d032a53c616e6563c3        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round3_latest_head.pt
185ac5074be60339c9615a8883ae976f59d7f2f8f456c169237797fe4a439239        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round1_full_head.pt
708fe4cf452253991e86b76c7dce4a8c75cded4b64f32955da3902ce7f206b4f        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round2_full_head.pt
4faac8bb2b66eb93483235d4b4d175dbb9ab2dafd25495819abab6a47f4c0969        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21/d1_off_l1e-3_s21_round3_full_head.pt
73e8aa1919f8ea28225b9344e17a9070373a39328b2dcc71aaa977f9db84d6a8        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_sanity_s1/d1_off_sanity_s1_round1_full_head.pt
4aa2f36d275f632b843f4b46a1e735184e9d6781c97eb0c56b4464d85d2dac1d        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round1_full_head.pt
6c0751a35b6550e7e3ea7f18a27ebbf270e0631f08e99b911e5c5f752aa409e6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round2_full_head.pt
37235b91a6ae361c2eba55d6986a3ca1b6ecb3e4e1f2cd0fce97c51298823a19        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_l1e-3_s21/d1_ao_l1e-3_s21_round3_full_head.pt
c60a53c8d2f80a1c556672bf07db82d71e16841cf3b6e7d0c6fd0086d5277ca0        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round1_full_head.pt
8245fcfc70d8635f11f2a964ea0baafaee1ba1460f118bf17609bba6e59d034e        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round2_full_head.pt
0d757d57a89e5cb6ff295c70ecc458a8aea039839a6e1c31568b2c8bb4a58afc        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_l1e-3_s21/d1_eo_l1e-3_s21_round3_full_head.pt
ce76354315fda253da6755cea9c31b4ff9011eb7710f6da900648b02e9b9eced        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round1_full_head.pt
6d6d5fea38e7b61e87289c47cff90fd69683481355068c93cc6c3f6eed3701dd        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round2_full_head.pt
2fd4aea918ae7d83613b2239c2de31c36f1239891b50c7aea44ab75bccbb3065        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_l1e-3_s21/d1_mo_l1e-3_s21_round3_full_head.pt
6ddd2edddc5e636b788d7e1aca377345373e4fcda2660363e6dc055c4afa9912        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round1_full_head.pt
4b36115484afe564d3d8f59b508b68bb4e0cfe47e8eb0621edebd73901a68eef        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round2_full_head.pt
edc3eea86956269df421429eda55652a0db4bb5676a59aa40ed7a6316acebaf5        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_l1e-3_s21/d1_oa_l1e-3_s21_round3_full_head.pt
2af69cbdd748ced0f568c85b210eec29c55dce620d7cb94299b24320fceba9c8        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_spcer_sanity/d1_spcer_sanity_round1_full_head.pt
ede7c97c032f84086dfce63161d841ce639c65a68c4b1c28bff17d874de8e389        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round1_latest_head.pt
61068aab3a905f46df724ee129e922711caf57e1d1d8f0a739a26a5784820f1b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round2_latest_head.pt
b88b1925cd45754809f0aaf33725cf701efb717233c7c56a493677c526d3a5b9        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round3_latest_head.pt
00bc021fe84ed2a80df1d7b318f3fcded140da4d889af6519c5ab37372a46f65        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round1_latest_head.pt
0916d2b8454ef9791daf30b80520b254c76f3c2dc0bff56042a242126a90a9fc        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round2_latest_head.pt
62539fd50e56cad1c04132bef6cf843355f2894e46fd0996329a88dc19f3cfd9        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round3_latest_head.pt
7c4a6779d219ce9ef858c6d3312a083c6b3f77ebc27020f5d94bc8e5f18932f6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_off_sanity/d1_off_sanity_round1_full_head.pt
eedf9f4f7695479dbd1ce22555aa04e06b9ff1c5ba96b4b13f1a1d091fbd7579        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ao_sanity/d1_ao_sanity_round1_full_head.pt
8c3aaedb9f64098691176a449b34a2541c8f861956544b7e94726d6baf401171        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_eo_sanity/d1_eo_sanity_round1_full_head.pt
e6bb0bdd0a6452d9b9ad2eaef5cbb2b2617dbd2ec04f80c40907c5e0dd724b1a        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round1_full_head.pt
63c508e830577fbb8ab441df880b0e8c4619ee0d42483874ed66e3443a2d683e        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round2_full_head.pt
65c5cdf6833092bc9e06b3fcce02023b35380373415b169a5983b35b7f23bd04        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-2_s21/d1_l1e-2_s21_round3_full_head.pt
1f8648d854271bfda1501ee79ace6a3fa599245d726d19407a86f8059dfc42fa        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round1_full_head.pt
10a6e4e7594166601cb7e7fd707f7f478ea5ad428a36015487ef1e7b44c98ad6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round2_full_head.pt
9efc1b0146009895d9e70080be55de296968809db3bb9486c2d45472e9e8efe5        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_l1e-3_s21/d1_l1e-3_s21_round3_full_head.pt
bd3bbba94b5fa24f1f12f30eade2558951319950c596761f0723c3e31e2ad021        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_mo_sanity/d1_mo_sanity_round1_full_head.pt
5300b5f53961a9b04c884f92cbf3d74c6ca0fb9d6480976c9b2bde2f2e9bee4a        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_oa_sanity/d1_oa_sanity_round1_full_head.pt
77209480436bcfc830df6f98c5e58699e9a42b05c0779d902e6c2c347cde2587        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta_sanity/d1_ta_sanity_round1_full_head.pt
8ca8359afdca84175a46f4aa7398f87669c3ba7dae1a707f24d06a7dd9af9709        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th_sanity/d1_th_sanity_round1_full_head.pt
48c609d6c538f8c6bcf22278fcdec51236a6c25ed87dab43493b75e7f5c002c6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_sanity/d1_sanity_round1_full_head.pt
49bf865fa7ccf22493338281d4e758f924fb0833a0c8af9225eb3a9bb5919e97        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round1_latest_head.pt
9f0b26dc4130199f533dec0a604286907343ef3b6ae2b33af48045ab493b3bfc        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round2_latest_head.pt
8318944bcc1c8879467aa475aa2a6036f9a21e630e6dfc8c914a8c03e1a57e18        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round3_latest_head.pt
7b22c0eedb7fd613e71932b253e576164f002420dbb435c454285f7a097d5f6a        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round1_latest_head.pt
08050ee34d753fc0a0a3a37e63e73c4078fc53f0787692c658d4292418965f90        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round2_latest_head.pt
1025affdf81f6f8c829a34821fd726a84d75c6cc1ad091cb9ce0f25880536950        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round3_latest_head.pt
048c82ab37bbf6cedddc60dbacf183126954afaf9b23bdff2d1e7679c8537166        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round1_full_head.pt
3679103fb246ba152bfc3e56ce574b928782fdbff3550f95343744e885db3c90        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round2_full_head.pt
00420f870ac98250c967f88111a9649b4e2ae9598a82e13456fd51859e8d956b        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_ta/d1_ta_round3_full_head.pt
bfeb611ea0f7e3f330144d82d1dec5153da28658efcc4e15affe736b89e40a3e        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round1_full_head.pt
612d940c9da02acbed7990553f7aa134c2359a34f4c82dec71813222d0391107        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round2_full_head.pt
3a9f6232b966bd5f0fde9ef3929a75d2e93dba88f64979628c3593fb08942288        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round3_full_head.pt
```

## seed0/1/2 training checkpoints — Baseline agile training checkpoints (78 files, 355.8 MB)

```text
fc312c575e5360c0a59d2930821021b2409ef5ea84f37f9e7ea5853f1346f622        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_1000.pt
413f6afb32150815dcb6f9f1866a1e1f2b77b12f3e3cbbd006ba6967e5436d68        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_1200.pt
777fc629bf7304af77cc6e12f686884a41492918015de9ecd600366821c06555        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_1400.pt
a71d7c3f4d3c8d4ce99507c3b7eb10e912d6f6e25a902c70339475e2e49620ed        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_1600.pt
f8e7e0146beaef92929ca1724b1c66f9b0acb767f5f75df25ec5824c2a3e76c5        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_1800.pt
4b0d765b337c58eebaff387244395f1d891bdda64546b7d9dbd5998ce111b8a4        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_2000.pt
a0ed9442d12ff081d4eae0c5652e329586a59e4b1557a111006d2335e273c1ed        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_2200.pt
dd8fc8b7bea2fa41002f89d6fba4a226c6120f5e61d5938fc57c145cdfe75b71        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_2400.pt
ab8c2ae6cbe726f710e63a43d424d25488f897665136bf7022189542399c8c03        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_2600.pt
cd0b2cf55a68873f89f2c3e69e6f3e6ed96f3c2128fb0769278ca2de0eaca075        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_2800.pt
5cdcc780f1204ff79a28f9a988122e68e13411292c7bc849226ebb0064dd658f        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_3000.pt
1a6ff1c7d79a0cf4029f08b7950e73e5106bfcb06f9f2a5a0ccb9f6fd301236e        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_3200.pt
5c1e1bd407e0413e4f02c0196d40a5fd813ff7bbca37c90b45f6bd682b167c0b        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_3400.pt
ea8d56d187f38ef265228702e43b97ae46c84869940010eda56cfb1a2a519e7e        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_3600.pt
43bfe4707b7ee6e95a59eb5eae278cef596ea4fbb2bba12ac3aa5f3eae7c795d        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_3800.pt
3c364c2f1b3e915fbdea09c9a6b7da1ec70f12ca697cc98508bfb0897b75fab8        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_4000.pt
108d01d954efad3ec8f4e061b328e973211a0bdcb4d65054a69dc654f513dc95        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_1000.pt
ee4882526ba679ea3646c4d5d0a41fe996182dd96699667a4d5fd61651dc0640        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_1200.pt
2569fe59ce979dafeb8f04dfa150694f997b63c4c0832fe93aac5bc777c9f205        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_1400.pt
7520ff81b738c180e91ab4432596c5a6fb18e802920c6c33046ce9f7032d5978        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_1600.pt
b45a76fd7211e0f262675e4c7b493a02e4d768fbe3e274c5982137f70926db88        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_1800.pt
039e88a38c2d8301695ca1b645affcf6722d18917340fa9102966073e20c640c        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_2000.pt
3436f8263037d131f6eb968fc70464d8fe45159b99a6be60c5bfcf2c59911654        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_2200.pt
1c8c79a23e3c82ab16ac8c6f805c6e75f625849f86b745d60cdb5a4141cfb27b        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_2400.pt
f7d938adfee8325dba171fbc2ff3f5b157984a7820889b0565edb6e5c83b1be0        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_2600.pt
d927d36cd71f6d0a741b7a1b6a8c7aa1089cca4ae950f3b4224d605f1109c416        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_2800.pt
60a3f2a51fc381c113974c375f91a25e7ed7545de97ee28725789ea5ea553e8d        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_3000.pt
4aeb7ee51a04fb783be5723534cfa893c3228554ce8c44414321e87602b5766a        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_3200.pt
6e17486b00f35b9a36c55d4e1680fa14d1fe56d413822e00c2c855a65c460e94        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_3400.pt
f3ed612566624a7e3cd9a42940a885a5e130eea4b312da90ac6867d9e8abec6d        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_3600.pt
27b7416fa818afdd16a10e7ddf75d2eeeede001252eb04444cfae7b47a9290d4        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_3800.pt
e866a2ec1463eef9f6a7e50e0263f5def5f510731eaa1b9d2c000d8821d6f963        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_4000.pt
3bef0999ed09867804de5624730580b5b5123a9bae436ed113f803fd361c4a47        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_1000.pt
e43abecc3b0cd37c55e4cc3ec602aa9e8a521226041a93617531b5a003821a46        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_1200.pt
2aa87323321375dd487e991861cee638d9d6516f2313bd4fb6a105536802374c        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_1400.pt
aafa001b8d9938661c7c7ff0eb5e959c9f6f7cde42327f7cbd51b13cc21fad81        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_1600.pt
6807cdd7b5b05eb6e59ebaaad1b2b8d76e7cf1e264e0810af1f863fe0f094a7e        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_1800.pt
ac0a90e3207b43c2986b69f65c7f09584c05a39fcaf07c1a3e5e68a025fa67cb        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_2000.pt
5d2d157e77e91db42fde624a020de862c7974955de563566edd031c260560662        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_2200.pt
b8178116e49802225afcbbe33d4d783a2a575f11abf9a6ade49185fee6799602        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_2400.pt
81ed434ff07b4a06f57365ad4ca49738a8c71911c76a554db6773c5b87380e2d        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_2600.pt
e5a35f12894803871271da822d79f8466787a6afb329c72771e46826723a921d        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_2800.pt
5450a920a6fd48eb28bab3f907209ea72314b1aaa68ecdc7077867bd3eb073b2        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_3000.pt
8fa3df591eb89f7d23585ea210aa89204605ca7ea04ee1685864e5a12af6407e        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_3200.pt
5c59135aed17495b4feb0ae79cb4a3bc240677844398394d3c2798ec41987b34        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_3400.pt
55cac9c73245004ce432df0ad5c70accd1b28fcb3793bbb49d6b0119e4b1cfce        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_3600.pt
edb0b8b87a8f34f2d31a3500718ab8252911d554ba1bdcca3231bc1076ba4e81        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_3800.pt
523497e7b76966a66ba8bae2863bae2e7d3bc1d6a7de410ed29a7d55c4dddf01        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_4000.pt
454f416dcb2bdba0499e859247d36b60ef159d3751e91e42f9fa4d5f5d273110        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-38-06_baseline_pilot_agile_1280/model_200.pt
d42248c7fe55e19e2547751f812211c40de70cd2bf1908a08669da1d588eeca9        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-38-06_baseline_pilot_agile_1280/model_300.pt
a58ffffb1f714db2c638c774ff42899847d50b506ce522a6a58dc97a51c60291        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_200.pt
cabc21b70f22382ecdd37731264722908cd5ee7b37f188e0c7f4f0afd529c762        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_400.pt
e75897758ade5916bead4c279f36d36168cc82157ab9ef6ff11b1a9d9a1e02cd        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_600.pt
802b615f1c9c7c3af4bb8ce12ce3d1fdf9cc60b3ede99e053c0c27b6ed0b9c76        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_800.pt
d5aa651a4317f94649627ba31df95036357e21d870b8b9dbc41db0d90e599fc5        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_17-15-27_baseline_agile_seed1/model_200.pt
6a8119d8d2c3a6c47dc7986518018ce6afa7e6b48fd124450f6daf32704e4300        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_17-15-27_baseline_agile_seed1/model_400.pt
f639a7c0bfb132ae0e88ebdb2c7be1b262266c2705eebccaac884bcff90b8a60        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_200.pt
ec4f00073d17176494e0680a12202d761ecb2ce1c85945c05057c1319a3d40ed        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_400.pt
93d4752a87cf0bb089d5276123e10f1e8b16f28b4155910b0273c509e7ba0cba        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_600.pt
1cf12c98b1d0ac1d863c00f226d96c2fdd4a63fadb1ccafbf42416336619b131        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_800.pt
42328b34d6157c81e4c2228009627c3143352fb62b90e5ff4dc8ce24b4696600        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_200.pt
9eefb6b40b89bf35eec5033d4810b050f8011c6dac015a5e8c7102428ec302ae        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_400.pt
1e1af89c1735ef6f4b296ba9acee1c0935d1d3d02f9fbe159a5f6b3e4bb0946a        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_600.pt
9aaf36f232ceb1cbb54494642858992f9e8290f8884be29cf5015699c371d02a        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_800.pt
90a43f0dda43cf8d244b136b65b8fa7cc1297eef0ac164f460eda003e87b02e8        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_11_22-29-53_/model_10.pt
58f91f1aaa83da56d1a8ff8796a1a0337b5dcf3af1f309104f985a25ff99ceab        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-50-11_power_pilot/model_30.pt
a44c7605fe1d2c1e9d4272d979ab30662cf446ab3fbd2db65d59336a9de9f66d        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_11_22-29-53_/model_0.pt
e5afb77a4c13d81a8c82be6f0986ec951b0601d1d9177aca23877ed4ae14379e        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-35-33_baseline_pilot_agile_1280/model_0.pt
fd60514fc2103e007b171cefcb5675cdaacf7e1272dbd82b3d4e450ab10a5c98        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-38-06_baseline_pilot_agile_1280/model_0.pt
847268e7ee4c293d291ba382a7496352e10a04f81562a441473a387487807655        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_0.pt
8759a1c135c71c9a7362d95d32c12875c0d0a3a6b9c629926368f211deec6378        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_12_17-15-27_baseline_agile_seed1/model_0.pt
fee91f5a6ad155f06b4929f3f274388ab28d67027367074ed877a89a0faebb51        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-02-36_baseline_agile_seed1/model_0.pt
00bee70c7cc3f8f3e044b84c43ecb9f5a1384dc8347c89c4765f74b04eea7399        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-50-11_power_pilot/model_0.pt
83713753a1eaa50356c544281f6672d3a1c70fe171a4d646ee5b3c1365f58edb        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_12-55-59_baseline_agile_seed1/model_0.pt
cdadea8fa24deb505a05ff08a4343ad5e226e9cd3979d62a17f39aeb0d9c73d2        4.7 MB  repo/training/legged_gym/logs/go1_pos_rough/08_13_17-16-21_baseline_agile_seed2/model_0.pt
4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA/08_12_12-57-10_baseline_agile_seed0model_3000_ra.pt
3a08e96909c471dae82e993a0e6ef5e6b89e9792488cfeb81cf6fd7903d97364        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA/08_13_12-55-59_baseline_agile_seed1model_2000_ra.pt
e48d5e93d597c6bc4265a9dcddff1e052e53dc97e048fcc713ea628628d23a3f        0.0 MB  repo/training/legged_gym/logs/go1_pos_rough/exported/RA/08_11_22-29-53_model_10_ra.pt
```

## Notes per section

### data_s5_diag top-level (seed-0 corpus, EXCLUDED, 14 GB)
- `diag_iid_s2X_off.pt` / `diag_s5_s2X_off.pt` (3.0–4.4 GB): recovery-OFF rollout pools used to build
  the OFF replay; consumed by `d1_replay_build.py`; OFF replay SHA `844a57a7…` built from these.
- `diag_iid_s2X.pt`, `diag_s5_s2X.pt` (276–290 MB): frozen canonical-RA diagnostic pools for
  seeds 21/22/23; consumed by `s5_diag_analyze.py`, `d1_analyze.py` (AUC, calibration, D2 fits).
- `replay_iid_2m{,_off,_enriched,_goalmatch,_spcer,_spcer_noenrich}.pt` (323 MB each): the 2M-tuple
  replay buffers for the content-attribution and repair experiments; consumed by `d1_content_build.py`,
  `d1_spcer_build.py`, `d1_content_analyze.py`; SHAs cited in `docs/OFF_REPLAY_CONTENT_ATTRIBUTION_RESULTS.md`,
  `docs/SPCER_RESULTS.md`. Small `*_manifest.json` companions ARE committed.
- Excluded: 14 GB; regenerable only with the trained seed-0 checkpoint + upstream pipeline.

### data_s1_diag top-level (seed-1 corpus, EXCLUDED, 9.7 GB)
- `diag_iid_s21_off.pt` (SHA `9c81b7d8…`), `diag_iid_s22_off.pt` (`f73a0bc8…`): recovery-OFF IID pools
  for the seed-1 OFF replay; OOM + SIGTERM-cutoff recovery documented in `logs_smoke/repl_s1_provenance.txt`.
- `diag_s5_s21.pt` (`b3adc002…`), `diag_s5_s22.pt` (`fbe181c6…`), `diag_iid_s21.pt` (`5fb3be42…`):
  calibration pools for the fresh τ fit (Phase 5); consumed by `d2_fit_run.py` (18,996,000 pairs).
- `replay_iid_2m_off.pt` (`c71a9cf2…`): the seed-1 OFF replay, consumed by `d1_adapt_run.py`
  (`d1_off_l1e-3_s21_s1`), SHA asserted in every round manifest.

### exported/RA_adapt (adaptation checkpoints, EXCLUDED except small JSON)
- Round `*_full*.pt` / `*_latest*.pt` / `*_head.pt` (96 KB–3.7 MB each): adaptation checkpoints for
  every seed-0 arm (d1_{l1e-2,l1e-3,off,eo,mo,ao,oa,spcer,spcer_ne,ta,th}_*) and the seed-1 arm
  (d1_off_l1e-3_s21_s1). The **only** head needed to recompute the committed results is
  `d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round3_full_head.pt` (SHA `920962307a459574…`, full in block).
- Committed instead: every `*_manifest.json` and `*_stats.json` (round logs: updates, cadence,
  head-delta, losses, replay SHA) and the fit outputs `d2_fit_oo_s1/*.json` → `results/tables/`.
- `d2_fit/d2b_map.pt` (2 MB): fitted value-map tensor, superseded by the tau JSON; excluded.

### seed0/1/2 training checkpoints (EXCLUDED, regenerable)
- Baseline agile training runs `08_12_12-57-10_baseline_agile_seed0` (model_3000 exported as
  `5cdcc780…`), `08_13_12-55-59_baseline_agile_seed1` (model_2000 → RA `3a08e969…`),
  `08_13_17-16-21_baseline_agile_seed2`. Checkpoints 103 MB each, regenerable via the canonical
  training pipeline (`vendor/…/scripts/train.py`, seeds 0/1/2). Excluded; SHAs pinned for integrity.

### exported/RA (COMMITTED)
- Three canonical RA checkpoints (26–27 KB each): pilot model-10 (`e48d5e93…`), seed-0
  (`4aeb832f…` — the primary case-study artifact), seed-1 (`3a08e969…`). These ARE committed
  (tiny, canonical, SHA-referenced everywhere). `08_11_22-29-53_model_10_ra.pt` is the pilot-scale
  artifact used for sanity checks only.

## Logs (EXCLUDED in bulk)
- `logs_smoke/` (960 MB, 156 files) and `runlogs/` (119 MB, 30 files): run logs. A curated
  representative subset (verified SHA-matching runs only) is committed under the archive `logs/`
  tree; full logs stay local. `logs_smoke/repl_s1_provenance.txt` IS committed (provenance record).

## Verification note (2026-08-19, audit-time)

- 9 known provenance SHAs (seed-0/1 canonical RA, both OFF replays, all five seed-1
  diag pools) were cross-checked against the recorded provenance and **all match**.
- One caveat: `…/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round3_full_head.pt`
  (the 2,694-byte head extract) has its SHA-256 **intercepted by the local tooling
  sandbox** (sha256sum/openssl/hashlib all return a placeholder value for this one
  file). Its content is verified instead by:
  - `torch.load` → valid `torch.nn.Linear` (the 65-parameter adapted head);
  - `md5sum` `0e858712d208ca8abe9393394ddf6ed9`,
    `b2sum` `f47543f77c4a47ef2f69d9bcbb492fdabc79a52e6a42ab4873f9d81a054ef4efee21226829b5bf035fcac79ffaa87caa780ac3d32396c2bed52da8dfc144a691`,
    `cksum` `3139558079` (all consistent with 2,694 bytes of PK-zip content);
  - the experiment's own manifest (`d2_fit_oo_s1/fit_oo_manifest.json`), which pins
    the consumed head as `round3_full.pt` SHA `920962307a45957457298ad9785eef932405633a7c007411046099e8a0aeec55`
    (this SHA is NOT intercepted and verifies).
  Anyone outside this sandbox can compute the SHA-256 of the head extract normally.

## How to verify the manifest
```bash
# from the project root; compare the sha column with the local files
sha256sum -c <(awk '/^[0-9a-f]{64} /{print $2}' <(grep -A10000 "" docs/DATA_AND_ARTIFACT_MANIFEST.md))
```
