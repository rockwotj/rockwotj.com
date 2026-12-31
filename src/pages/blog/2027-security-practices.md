---
layout: ../../layouts/BlogPost.astro
title: "Table-Stakes Software Engineering Security Practices for 2027"
date: "2026-12-31T12:00:00Z"
readTime: 8
---

At the end of 2026, with all the advancements in models, I'm sure everybody has heard of or been affected by some sort of security breach.

Off the top of my head, there's the [1Password breach](https://1password.com/blog/update-on-nov-2026-security-incident), where an employee's GitHub account got hacked and the attacker got access to everything from the source code to the CI/CD systems. The big [HashiCorp outage](https://discuss.hashicorp.com/t/hcsec-2026-64-security-update-regarding-hashicorp-ci-systems-updated-december-17-2026/78844) also involved a compromise of their CI systems (which I'm assuming were on GitHub). It took them about a week to figure it out. [Pipedream was down for a week](https://status.pipedream.com/incidents/b0z0nrj3gdk9), and it's not really clear to me what the root cause of their cybersecurity incident was.

I think everybody needs to step up their DevOps practices. Beyond the usual authentication and authorization checks in your application, here are a few things I've done recently that I think everybody should be doing.

## 1. Move deployments off GitHub Actions

GitHub is a huge target. You can see that in this [latest GitHub incident](https://x.com/Vlad_GitHub/status/2138433630821396500), which I [tweeted](https://x.com/rockwotj/status/2138488502186619001) about:

> GitHub Actions is a huge target - I'm sure the team is working hard to keep them secure, but going for GitHub creds and this is the same way 1Password had their breach AFAIK. At Tasklet we've been moving towards removing any kind of deploy actions or workflows that would need to handle 3rd party secrets from Actions, instead we are doing a pull based deploy from our cloud provider and you have to go through 2FA to invoke the workflow in the cloud that has readonly access to our GitHub. I think this is the way to go TBH - treat GitHub as a pull only source and deploy and release from more locked down places like GCP and AWS.

So the first thing I'd do from a DevOps perspective is move deployment pipelines off GitHub Actions. Whether you're using GitHub-hosted runners, self-hosted runners, or anything else, I'd only use GitHub Actions for CI on the code itself. Any kind of continuous deployment or manually triggered release to app stores, desktop apps, or backend cloud infrastructure should move off GitHub, in my opinion. GitHub's just a really big target, and it's going to be the first thing everybody goes for.

![Inverting deployments from GitHub push to cloud pull](/blog/images/github-push-vs-cloud-pull.png)

Instead, I think those pipelines should move into the cloud, specifically the hyperclouds who take security seriously. At Tasklet, we use GCP. We've built a pipeline where we pull the code out of GitHub (read-only) and build it entirely in the cloud.

We built a little dashboard secured behind GCP's [Identity-Aware Proxy](https://docs.cloud.google.com/iap/docs/concepts-overview), which requires [IAM](https://docs.cloud.google.com/iam/docs/overview) access and 2FA to get in. You use a YubiKey or a passkey, and you've got about 30 minutes to deploy before you have to go through 2FA again.

The deployment project has separate [service accounts](https://docs.cloud.google.com/iam/docs/service-account-overview) with fine-grained permissions for each step. All the build account can do is pull the code from GitHub and push the artifacts to an [Artifact Registry](https://docs.cloud.google.com/artifact-registry/docs/overview) that can sign and attest to them. So in case there are any issues in the build pipeline, that's locked down.

Once the build is done, deploying requires human approval. Staging and production have separate workflows, each with its own credentials and fine-grained permissions. Only a handful of people can trigger either workflow, and they have to go through 2FA within that short window.

Making changes to the project itself requires [GCP PAM](https://docs.cloud.google.com/iam/docs/pam-overview), which is how we get break-glass credentials. You have to record an audit trail and go through 2FA to make edits to the infrastructure itself, and those sessions last about an hour. So every day you need to make changes, you have to go through 2FA again. These credentials aren't very long-lived.

It's not like break-glass gives you full permissions to everything. Different levels of access can require different approvals. For example, getting full ownership of a project may require another teammate to sign off on it.

I think it's really important to be disciplined about how you structure your deployment pipelines and to get them off developer laptops and into the hyperclouds. With all the agents running on those laptops, they're easy targets for prompt injection, phishing, and other social engineering attacks.

## 2. Move to post-quantum encryption and automated rotation

I [wrote about this on the Tasklet blog](https://tasklet.ai/blog/2026-12-04-post-quantum) earlier this month. We've moved everything we can to post-quantum encryption. That way, as other systems come up to speed on the new guidelines, we're already there and ready to use it.

All of our internal service communication goes over mTLS and uses certificates signed with ML-DSA-65. Those certificates get rotated automatically every week, and we can rotate all of our credentials quickly.

More generally, make sure you have good, secure, automated rotation infrastructure. For credentials you can't rotate automatically yet, limit their access now. Going forward, require either automated rotation or a really easy-to-follow guide for rotating any new credentials.

## 3. Limit credential scope, proxy local dev, and move off static keys

Another thing is limiting what these credentials can access and how many places you need to update them.

One thing we've done at Tasklet for local development is set up a single proxy that all the credentials flow through. You only need your own credentials to spin up a dev environment, and every dev environment uses that proxy. Basically, that gives us one place to manage credentials, and developer laptops never have direct access to credentials for third-party systems (whether you're using inference providers or whatever else).

We also try to use OIDC-based credentials everywhere we can and get rid of static credentials like API keys. For the API keys we still use, we either have automated rotation or we're working toward it. Obviously I don't want to do a ton of busywork here. I have to imagine there's a startup that's going to use AI or something to automate key rotation for legacy systems that don't have good OIDC support.

In general, we're moving toward systems that don't rely on static private keys being sent around. And if we do have to use them, we keep them in a gateway so there's only one place that uses them.

## 4. Close the loop on CVE and dependency patching

There's zero reason why patching CVEs and dependencies shouldn't be a closed loop at this point.

With AI, you can just completely automate it. Maybe you get a report in Slack when stuff changes so you can go peek around. But with a single subscription to one of the frontier labs, you can run the latest models periodically to patch dependencies as updates come out. Those agents can even go validate that the dependencies themselves are safe and don't have malware injected into them.

At Tasklet, we also have a 24-hour minimum release policy for dependencies (unless it's a really serious thing we know about) so we're not getting pwned by some third-party software package that's been compromised. For example, in August 2026, the ChainDrop worm spread through compromised releases of npm packages like [keyv](https://unit42.paloaltonetworks.com/chaindrop-npm-worm-analysis/) and [flat-cache](https://www.csa.gov.sg/alerts-and-advisories/advisories/ad-2026-009/). Nobody wants to deal with patching dependencies by hand anyway.

## 5. Run continuous red-teaming and security scans

If you can get access to the security programs that the major AI labs provide, I would highly recommend those. You should additionally use open models. They're really good at this kind of work in my opinion.

At work, we've been using a lot of DeepSeek and Kimi. If we get flagged for cyber or something from a model, we can have DeepSeek continuously try to break our infrastructure from a red-teaming perspective, and then also do lots of scans when possible with the frontier labs from more of a defensive auditing perspective, alongside open models.

Having a diversity of thought and approaches from these different models, both closed and open, helps a lot. Actually being able to red-team with open models is quite a game changer. Almost every time I've seriously sat down to do this, I've uncovered something. Sometimes it's a known issue or it's not practical to exploit. Sometimes it's something I need to fix.

If you're not doing this, it's highly likely that somebody else will, and they will find a vulnerability. So it's always better to do it yourself first. I've found that taking a white hat approach instead of a black hat one has helped me find and confirm vulnerabilities a lot faster, especially on new launches and new features.

---

As AI continues to compress timelines, I'm taking an even harder look at security. I want people to be able to depend on what I build. I think what will separate vibe coders from serious software businesses is whether they take security seriously and do it well. You can only earn that trust with a good track record.

Thanks for reading.
