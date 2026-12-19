# Regenerates the reference results in glmm_reference.json: write each data set of the JSON to /tmp/ref/<name>.csv (columns g,x1,x2,y,n,steps), then run this script.
suppressMessages({library(glmmTMB); library(jsonlite)})
meta <- fromJSON("/tmp/ref/meta.json"); out <- list()
for (nm in names(meta)) {
  d <- read.csv(sprintf("/tmp/ref/%s.csv", nm)); fam <- meta[[nm]]
  if (fam == "nb") m <- glmmTMB(y ~ x1 + x2 + (1|g) + offset(log(steps)), data=d, family=nbinom2, REML=FALSE)
  if (fam == "poisson") m <- glmmTMB(y ~ x1 + x2 + (1|g) + offset(log(steps)), data=d, family=poisson, REML=FALSE)
  if (fam == "binomial") m <- glmmTMB(cbind(y, n-y) ~ x1 + x2 + (1|g), data=d, family=binomial, REML=FALSE)
  s <- summary(m)$coefficients$cond
  out[[nm]] <- list(family=fam, beta=unname(s[,1]), se=unname(s[,2]), sigma=attr(VarCorr(m)$cond$g,"stddev")[[1]],
    alpha=if (fam=="nb") 1/sigma(m) else NA, loglik=as.numeric(logLik(m)), converged=(m$fit$convergence==0))
}
write(toJSON(out, auto_unbox=TRUE, digits=10, na="null"), "/tmp/ref/ref.json")
