# Regenerates the interaction-test references in glmm_interaction_reference.json: write each data set to /tmp/ref2/<name>.csv
# (columns Egyed_ID,ti,f,y,steps) and /tmp/ref2/names.json, then run this script. nbinom2, offset log(steps), animal intercept;
# full model factor(ti)*f against factor(ti)+f, ML. Gives the chi-square LRT and a parametric bootstrap p (NSIM replicates).
suppressMessages({library(glmmTMB); library(jsonlite)})
NSIM <- 300; set.seed(2026)
out <- list()
for (nm in fromJSON("/tmp/ref2/names.json")) {
  d <- read.csv(sprintf("/tmp/ref2/%s.csv", nm)); d$ti <- factor(d$ti); d$f <- factor(d$f)
  m1 <- glmmTMB(y ~ ti * f + (1|Egyed_ID) + offset(log(steps)), data=d, family=nbinom2, REML=FALSE)
  m0 <- glmmTMB(y ~ ti + f + (1|Egyed_ID) + offset(log(steps)), data=d, family=nbinom2, REML=FALSE)
  lr <- as.numeric(2 * (logLik(m1) - logLik(m0))); dfd <- length(fixef(m1)$cond) - length(fixef(m0)$cond)
  ge <- 0; done <- 0
  sims <- simulate(m0, nsim=NSIM)
  for (i in seq_len(NSIM)) {
    d2 <- d; d2$y <- sims[[i]]
    r <- try({a <- update(m1, data=d2); b <- update(m0, data=d2); 2 * (logLik(a) - logLik(b))}, silent=TRUE)
    if (inherits(r, "try-error") || !is.finite(r)) next
    done <- done + 1; if (r >= lr - 1e-9) ge <- ge + 1
  }
  out[[nm]] <- list(lr=lr, df=dfd, p_chi2=pchisq(lr, dfd, lower.tail=FALSE), p_boot=(ge + 1) / (done + 1), n_boot=done)
}
write(toJSON(out, auto_unbox=TRUE, digits=10), "/tmp/ref2/ref.json")
